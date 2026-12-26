"""PSNR/SSIM of tomopari variants against projections the methods did not get.

usage: 35-Evaluate_Variants.py SCAN --shift S --out DIR [--variants base pad ...] [--size 512] [--methods ...] [--wide]

Same protocol as 33-Evaluate_GroundTruth.py: the methods get every 5th projection and the reference is the
ramp FBP of all / of the unseen projections, with the same preprocessing; PSNR/SSIM are taken in the circle
after a linear fit. With --wide, a second reference covers the whole field of view, including what a shift
without padding cuts off.
"""
import argparse, contextlib, io, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, torch, cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tomopari" / "src"))
spec = importlib.util.spec_from_file_location("ev", HERE / "33-Evaluate_GroundTruth.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
from tomopari.processors.OPTProcessor import OPTProcessor, Rec_Modes
from tomopari.processors import functions_utils as fu

DEFAULT = dict(absorbance=False, pad=False, filter="ramp", pad_wide=False)
VARIANTS = {
    "base": {},
    "pad": dict(pad=True),
    "pad_wide": dict(pad=True, pad_wide=True),
    "absorb": dict(absorbance=True),
    "pad_absorb": dict(pad=True, absorbance=True),
    "hann": dict(filter="hann"),
    "hamming": dict(filter="hamming"),
    "cosine": dict(filter="cosine"),
    "shepp": dict(filter="shepp-logan"),
}

def load_rows(folder, rows):
    import tifffile, re
    files = sorted((f for f in folder.glob("*.tif*") if re.search(r"_\d+$", f.stem)), key=lambda p: int(p.stem.split("_")[-1]))
    stack = np.stack([tifffile.imread(f)[rows] for f in files])
    return np.moveaxis(stack, 1, 2).astype(np.float32)

def prepare(scan, shift, v, flat):
    x = scan
    if v["absorbance"]: x = fu.to_absorbance(x, flat)
    if v["pad"]: return fu.pad_and_shift_detector(x, shift, 1)
    return ev.shifted(x, shift)

def run_method(sparse, mode, size, k, v, half=False):
    proc = OPTProcessor(); proc.rec_process = mode.value; proc.resize_val = size; proc.iterations = k
    proc.theta = sparse.shape[0]; proc.is_half_rotation = half
    proc.filter_FBP = v["filter"]
    batch = 8 if size <= 512 else 4
    vols, sec = [], 0.0
    for s in range(0, sparse.shape[2], batch):
        data = proc.resize_batch(sparse[:, :, s:s + batch])
        data = np.ascontiguousarray(data.transpose(1, 0, 2), dtype=np.float32)
        t = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            vols.append(np.asarray(proc.reconstruct(data), dtype=np.float32))
        torch.cuda.synchronize(); sec += time.perf_counter() - t
    proc.release(); torch.cuda.empty_cache()
    return np.concatenate(vols, axis=2), sec / sparse.shape[2]

def embed(vol, n_wide, pad):
    """Put an (N,N,Z) reconstruction into the (n_wide,n_wide) frame of the wide reference."""
    n = vol.shape[0]
    if n == n_wide: return vol
    out = np.zeros((n_wide, n_wide, vol.shape[2]), np.float32)
    if pad:   # same object, coarser pixels: resample
        for z in range(vol.shape[2]): out[..., z] = cv2.resize(vol[..., z], (n_wide, n_wide), interpolation=cv2.INTER_LINEAR)
    else:     # cropped field of view: nothing outside
        o = (n_wide - n) // 2
        out[o:o + n, o:o + n] = vol
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", type=Path); ap.add_argument("--shift", type=float, required=True)
    ap.add_argument("--variants", nargs="+", default=["base"]); ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--methods", nargs="+", default=["FBP", "ToMoDL4", "FAST4"])
    ap.add_argument("--rows", type=int, nargs=3, default=(300, 1300, 16)); ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--wide", action="store_true")
    a = ap.parse_args()
    scan = load_rows(a.scan, np.linspace(*a.rows[:2], a.rows[2]).astype(int))
    total = scan.shape[0]
    flat = float(np.percentile(scan[0], 99)) if False else float(fu.flat_field_estimate(__import__("tifffile").imread(sorted(a.scan.glob("*_0000.tif*"))[0])))
    given = np.arange(0, total, a.step); unseen = np.setdiff1d(np.arange(total), given)
    angles = np.linspace(0, 2 * np.pi, total, endpoint=False)
    M = {"FBP": (Rec_Modes.FBP_GPU, 0)}
    for k in (2, 4, 6): M[f"ToMoDL{k}"] = (Rec_Modes.TOMODL_GPU, k); M[f"FAST{k}"] = (Rec_Modes.UNET_GPU, k)
    results = {"scan": a.scan.name, "shift": a.shift, "size": a.size, "given": int(len(given)), "flat": flat, "variants": {}}
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.variants:
        v = {**DEFAULT, **VARIANTS[name]}
        prepared = prepare(scan, a.shift, v, flat)
        size = a.size
        wide = None
        if a.wide:
            Wd = prepared.shape[1] if v["pad"] else scan.shape[1] + 2 * int(np.ceil(abs(a.shift)))
            n_wide = int(round(a.size * Wd / scan.shape[1]))
            pv = {**v, "pad": True}
            pw = prepare(scan, a.shift, pv, flat)
            p_ = OPTProcessor(); p_.resize_val = n_wide
            dw = p_.resize_batch(pw)
            wide = {"all": ev.backproject(dw, angles), "unseen": ev.backproject(dw[unseen], angles[unseen])}
            if v["pad_wide"]: size = n_wide
        p_ = OPTProcessor(); p_.resize_val = size
        dense = p_.resize_batch(prepared)
        refs = {"all": ev.backproject(dense, angles), "unseen": ev.backproject(dense[unseen], angles[unseen])}
        rows, imgs = {}, {"reference": refs["all"][..., a.rows[2] // 2]}
        if wide is not None: imgs["wide_reference"] = wide["all"][..., a.rows[2] // 2]
        for m in a.methods:
            mode, k = M[m]
            vol, per = run_method(prepared[given], mode, size, k, v)
            r = {"ms_per_slice": per * 1000}
            for label, ref in refs.items():
                sc = np.mean([ev.score(vol[..., z], ref[..., z]) for z in range(vol.shape[2])], axis=0)
                r[f"psnr_{label}"], r[f"ssim_{label}"] = map(float, sc)
            if wide is not None:
                ve = embed(vol, wide["unseen"].shape[0], v["pad"] and not v["pad_wide"] or False) if not v["pad_wide"] else vol
                for label, ref in wide.items():
                    sc = np.mean([ev.score(ve[..., z], ref[..., z]) for z in range(vol.shape[2])], axis=0)
                    r[f"wide_psnr_{label}"], r[f"wide_ssim_{label}"] = map(float, sc)
            rows[m] = r; imgs[m] = vol[..., a.rows[2] // 2]
            if wide is not None: imgs[m + "_wide"] = ve[..., a.rows[2] // 2]
            print(f"{a.scan.name[-8:]} {name:14s} {m:8s} " + "  ".join(f"{k_}={v_:.3f}" for k_, v_ in r.items()), flush=True)
        results["variants"][name] = rows
        np.savez_compressed(a.out / f"img_{name}_{size}.npz", **imgs)
    (a.out / f"scores_{a.size}.json").write_text(json.dumps(results, indent=1))

if __name__ == "__main__":
    main()
