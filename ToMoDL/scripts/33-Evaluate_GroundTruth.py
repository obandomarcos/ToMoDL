"""
Score the tomopari reconstructions of a sparse scan against a dense one.

The folder holds every projection of one 360 degree scan. The methods get one
projection out of ``--step`` and are compared with the ramp-filtered
backprojection of

    all     every projection
    unseen  only the projections the methods did not get, so that the noise of
            their input cannot raise the score

PSNR and SSIM are computed inside the circle, after a linear intensity fit.

Usage:
    python 33-Evaluate_GroundTruth.py SCAN_DIR [--sizes 256 512] [--output DIR]
    python 33-Evaluate_GroundTruth.py SCAN_DIR --source OTHER/tomopari/src
"""

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from skimage.metrics import structural_similarity


def load_rows(folder, rows):
    """Selected rows of every projection, as (theta, Q, Z) float32."""
    files = sorted(folder.glob("*.tif*"), key=lambda p: int(p.stem.split("_")[-1]))
    if not files:
        raise SystemExit(f"no TIFF file in {folder}")
    stack = np.stack([tifffile.imread(f)[rows] for f in files])  # (theta, Z, Q)
    return np.moveaxis(stack, 1, 2).astype(np.float32)


def backproject(sinograms, angles):
    """Ramp-filtered backprojection of (theta, Q, Z) sinograms -> (Q, Q, Z)."""
    from QBI_radon import Radon

    radon = Radon(angles, circle=True, filter_name="ramp", device="cuda")
    batch = torch.from_numpy(np.ascontiguousarray(sinograms.transpose(2, 1, 0))[:, None]).cuda()
    images = [radon.filter_backprojection(part).cpu() for part in batch.split(4)]
    return torch.cat(images)[:, 0].numpy().transpose(1, 2, 0)


def shifted(sinograms, shift):
    """(theta, Q, Z) sinograms with the detector moved by ``shift`` pixels."""
    from tomopari.processors.functions_utils import shift_volume_one_axis_cv2

    moved = shift_volume_one_axis_cv2(np.ascontiguousarray(sinograms.transpose(1, 0, 2)), shift, axis=0)
    return np.ascontiguousarray(moved.transpose(1, 0, 2), dtype=np.float32)


def estimate_axis_shift(sinograms, limit=40):
    """Shift for which the two half turns give the most similar images."""
    n = sinograms.shape[0]
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    sample = sinograms[:, :, :: max(1, sinograms.shape[2] // 4)]
    q = sinograms.shape[1]
    centre = slice(q // 5, 4 * q // 5)

    def agreement(shift):
        moved = shifted(sample, shift)
        first = backproject(moved[: n // 2], angles[: n // 2])[centre, centre]
        second = backproject(moved[n // 2 :], angles[n // 2 :])[centre, centre]
        return np.mean([np.corrcoef(first[..., z].ravel(), second[..., z].ravel())[0, 1] for z in range(moved.shape[2])])

    best = max(range(-limit, limit + 1, 4), key=agreement)
    return float(max(np.arange(best - 4, best + 4.5, 0.5), key=agreement))


def score(image, reference):
    """(PSNR, SSIM) inside the circle, after a linear intensity fit."""
    n = reference.shape[0]
    y, x = np.mgrid[-1 : 1 : n * 1j, -1 : 1 : n * 1j]
    inside = x * x + y * y <= 0.9**2
    low, high = np.percentile(reference[inside], [0.5, 99.5])
    gain, offset = np.polyfit(image[inside], reference[inside], 1)
    fitted = np.where(inside, gain * image + offset, 0)
    reference = np.where(inside, reference, 0)
    mse = np.mean((fitted - reference)[inside] ** 2)
    ssim = structural_similarity(fitted, reference, data_range=high - low)
    return 10 * np.log10((high - low) ** 2 / mse), ssim


def reconstruct(sinograms, mode, size, iterations, half_rotation):
    """One method of tomopari, called in batches as the widget does."""
    from tomopari.processors.OPTProcessor import OPTProcessor, Rec_Modes

    processor = OPTProcessor()
    processor.rec_process = mode.value
    processor.resize_val = size
    processor.iterations = iterations
    processor.theta = sinograms.shape[0]
    processor.is_half_rotation = half_rotation

    batch = 8 if size <= 512 else 4 if size <= 1024 else 1
    if mode == Rec_Modes.TWIST_CPU:
        # before the parallel version, TwIST reconstructed one slice per call
        batch = sinograms.shape[2] if "tomopari.processors.twist_batch" in sys.modules else 1

    volumes, seconds = [], 0.0
    for start in range(0, sinograms.shape[2], batch):
        data = processor.resize_batch(sinograms[:, :, start : start + batch])
        data = np.ascontiguousarray(data.transpose(1, 0, 2), dtype=np.float32)
        began = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            volumes.append(np.asarray(processor.reconstruct(data), dtype=np.float32))
        seconds += time.perf_counter() - began
    torch.cuda.empty_cache()
    return np.concatenate(volumes, axis=2), seconds / sinograms.shape[2]


def main():
    default_source = Path(__file__).resolve().parents[2] / "tomopari" / "src"
    parser = argparse.ArgumentParser(description="Evaluate tomopari against a densely sampled scan.")
    parser.add_argument("scan", type=Path)
    parser.add_argument("--source", type=Path, default=default_source, help="tomopari source tree to test")
    parser.add_argument("--output", type=Path, default=Path("evaluation"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--iterations", type=int, nargs="+", default=[2, 4, 6], help="K of ToMoDL and FAST")
    parser.add_argument("--twist-sizes", type=int, nargs="*", default=[256], help="sizes that also run TwIST")
    parser.add_argument("--rows", type=int, nargs=3, default=(300, 1300, 16), metavar=("FIRST", "LAST", "COUNT"))
    parser.add_argument("--step", type=int, default=5, help="the methods get every step-th projection")
    parser.add_argument("--axis-shift", type=float, help="detector pixels; estimated from the scan when omitted")
    parser.add_argument("--no-align", action="store_true", help="give the methods the unaligned projections")
    parser.add_argument("--half-rotation", action="store_true", help="give the methods the first 180 degrees only")
    args = parser.parse_args()

    sys.path.insert(0, str(args.source.resolve()))
    from tomopari.processors.OPTProcessor import OPTProcessor, Rec_Modes

    scan = load_rows(args.scan, np.linspace(args.rows[0], args.rows[1], args.rows[2]).astype(int))
    total = scan.shape[0]
    shift = estimate_axis_shift(scan) if args.axis_shift is None else args.axis_shift
    print(f"{total} projections, {scan.shape[2]} slices, axis shift {shift:+.1f} px")

    aligned = shifted(scan, shift)
    given = np.arange(0, total // 2 if args.half_rotation else total, args.step)
    unseen = np.setdiff1d(np.arange(total), given)
    sparse = (scan if args.no_align else aligned)[given]
    angles = np.linspace(0, 2 * np.pi, total, endpoint=False)

    methods = [("FBP", Rec_Modes.FBP_GPU, 0)]
    methods += [(f"ToMoDL K={k}", Rec_Modes.TOMODL_GPU, k) for k in args.iterations]
    methods += [(f"FAST K={k}", Rec_Modes.UNET_GPU, k) for k in args.iterations]

    args.output.mkdir(parents=True, exist_ok=True)
    results = {"axis_shift": shift, "given": len(given), "sizes": {}}
    for size in args.sizes:
        processor = OPTProcessor()
        processor.resize_val = size
        dense = processor.resize_batch(aligned)
        references = {
            "all": backproject(dense, angles),
            "unseen": backproject(dense[unseen], angles[unseen]),
        }
        rows, images = {}, {"reference": references["all"]}
        twist = [("TwIST", Rec_Modes.TWIST_CPU, 0)] if size in args.twist_sizes else []
        for name, mode, k in methods + twist:
            volume, per_slice = reconstruct(sparse, mode, size, k, args.half_rotation)
            images[name] = volume
            rows[name] = {"seconds_per_slice": per_slice}
            for label, reference in references.items():
                values = [score(volume[..., z], reference[..., z]) for z in range(volume.shape[2])]
                rows[name][f"psnr_{label}"], rows[name][f"ssim_{label}"] = map(float, np.mean(values, axis=0))
            r = rows[name]
            print(
                f"{size:5d} px  {name:14s} all {r['psnr_all']:6.2f} dB {r['ssim_all']:.3f}"
                f"   unseen {r['psnr_unseen']:6.2f} dB {r['ssim_unseen']:.3f}   {per_slice * 1000:7.0f} ms/slice"
            )
        results["sizes"][size] = rows
        middle = scan.shape[2] // 2
        np.savez_compressed(args.output / f"slice_{size}.npz", **{k: v[..., middle] for k, v in images.items()})

    (args.output / "scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
