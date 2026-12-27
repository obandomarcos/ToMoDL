"""Fine-tune the denoiser of the unrolled model on sparse -> dense pairs of real scans.

usage: 34-Finetune_Denoisers.py MODEL(unet|resnet) OUT.ckpt [--size 512] [--steps N] [--batch B] [--lr LR] [--split A|B]
Scans are read from datasets/EMBO; their names and axis shifts are in TRAIN and VAL below.
Split A: train 16-23-19 (absorbance), 15-51-26 (absorbance), 16-35-34, 07_05 ; held out 18-51-52, 19-11-08 (absorbance).

Tomopari loads only the original weights; a checkpoint written here is not used unless you copy it in.
Settings of the first trials: --steps 2000 (unet), --steps 2500 --batch 1 (resnet), --size 256 --steps 1500.
"""
import argparse, importlib.util, sys, time
import numpy as np, torch, torch.nn.functional as F, tifffile
from pathlib import Path
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("eval_variants", HERE / "35-Evaluate_Variants.py")
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
M = sys.modules["tomopari.processors.OPTProcessor"]
D = HERE.parents[1] / "datasets" / "EMBO"
dev = torch.device("cuda")
SIZE = 512

TRAIN = [("2026_07_08-16-23-19", 17, True), ("2026_07_06-15-51-26", -202, True), ("2026_07_08-16-35-34", 15, False), ("2026_07_05-16-23-32", -255, False)]
VAL = [("2026_07_08-18-51-52", -122, False), ("2026_07_08-19-11-08", -121, True)]

def circle(n, r=0.9):
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    return torch.from_numpy((x * x + y * y <= r * r)).to(dev)

def build(name, shift, absorb, rows, step):
    folder = D / name
    scan = E.load_rows(folder, rows)
    flat = float(E.fu.flat_field_estimate(tifffile.imread(sorted(folder.glob("*_0000.tif*"))[0])))
    v = {**E.DEFAULT, "absorbance": absorb, "pad": True}
    prepared = E.prepare(scan, shift, v, flat)
    p = M.OPTProcessor(); p.resize_val = SIZE
    dense = p.resize_batch(prepared)
    total = dense.shape[0]; angles = np.linspace(0, 2 * np.pi, total, endpoint=False)
    given = np.arange(0, total, step); unseen = np.setdiff1d(np.arange(total), given)
    target = E.ev.backproject(dense[unseen], angles[unseen])          # (N,N,Z)
    radon = M.radon_thrad(np.linspace(0, 2 * np.pi, len(given), endpoint=False), circle=True, ratio_circle=1, filter_name=None, device=dev)
    xs = []
    with torch.inference_mode():
        for z in range(0, dense.shape[2], 8):
            sino = torch.from_numpy(np.ascontiguousarray(dense[given][:, :, z:z + 8].transpose(2, 1, 0)))[:, None].to(dev)
            x = radon.filter_backprojection(M.ramp_filter_torch(sino, device=dev))
            xs.append(M.normalize_images_zscore(x).cpu())
    del radon
    x0 = torch.cat(xs).clone()
    tgt = torch.from_numpy(np.ascontiguousarray(target.transpose(2, 0, 1)))[:, None].clone()
    return dict(name=name, step=step, n=len(given), x0=x0, target=tgt)

def zs(x, m):   # z-score inside the circle
    mean = (x * m).sum((1, 2, 3), keepdim=True) / m.sum()
    var = (((x - mean) * m) ** 2).sum((1, 2, 3), keepdim=True) / m.sum()
    return (x - mean) / var.sqrt()

class DiffRadon(M.radon_thrad):
    forward = M.radon_thrad.forward.__wrapped__
    filter_backprojection = M.radon_thrad.filter_backprojection.__wrapped__

def make_model(kind, n, shared=None, weights=None):
    d = {"use_torch_radon": True, "metric": "psnr", "K_iterations": 4, "number_projections": n, "acceleration_factor": 20, "lambda": 0.5,
         "is_half_rotation": False, "use_shared_weights": True, "denoiser_method": "U-Net" if kind == "unet" else "resnet",
         "resnet_options": {"number_layers": 8, "kernel_size": 3, "features": 64, "in_channels": 1, "out_channels": 1, "stride": 1,
                            "use_batch_norm": True, "init_method": "xavier", "device": dev},
         "in_channels": 1, "out_channels": 1, "device": dev, "iter_conjugate": 5}
    model = M.ToMoDL(d)
    names = {512: ("tomodl512_Unet_sd.ckpt", "tomodl500_sd.ckpt"), 256: ("tomodl256_Unet_sd.ckpt", "tomodl100_state_dict.ckpt")}[SIZE]
    ck = weights or str(Path(M.__file__).parent / names[0 if kind == "unet" else 1])
    model.load_state_dict(torch.load(ck, map_location=dev, weights_only=True), strict=True)
    model.to(dev).eval()
    if kind == "resnet" and SIZE > 256:   # as OPTProcessor does above 256 px
        model.lam = torch.nn.Parameter(torch.tensor([model.lam.item() * SIZE / 512], requires_grad=False, device=dev))
        model.AtA.lam = model.lam
    if shared is not None:
        model.dw = shared.dw
    model.AtA.radon = DiffRadon(thetas=model.AtA.angles, circle=True, device=dev, filter_name=None)
    return model

@torch.no_grad()
def validate(models, vals, K, mask):
    res = {}
    for s in vals:
        m = models[s["n"]]; m.K = K
        scores = []
        for z in range(0, s["x0"].shape[0], 4):
            out = m(s["x0"][z:z + 4].to(dev))["dc%d" % K]
            m.AtA.radon.clear_cache()
            for i in range(out.shape[0]):
                scores.append(E.ev.score(out[i, 0].cpu().numpy(), s["target"][z + i, 0].numpy())[0])
        res[s["name"][-8:]] = float(np.mean(scores))
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("kind"); ap.add_argument("out"); ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--rows", type=int, default=96); ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--split", default="A", help="A: train 16-23-19 15-51-26 16-35-34 07_05, val 18-51-52 19-11-08; B: train the 07_08 scans, val 07_05 and 15-51-26")
    a = ap.parse_args()
    SIZE = a.size
    if a.split == "B":
        ALL = {n[-8:]: (n, sh, ab) for n, sh, ab in TRAIN + VAL}
        TRAIN = [ALL[k] for k in ("16-23-19", "16-35-34", "18-51-52", "19-11-08")]
        VAL = [ALL[k] for k in ("16-23-32", "15-51-26")]
    t0 = time.time()
    train_rows = np.linspace(250, 1500, a.rows).astype(int)
    val_rows = np.linspace(300, 1300, 16).astype(int)
    train = [build(n, sh, ab, train_rows, st) for (n, sh, ab) in TRAIN for st in (5,)]
    val = [build(n, sh, ab, val_rows, 5) for (n, sh, ab) in VAL]
    print("data ready", time.time() - t0, [(s["name"][-8:], s["n"], tuple(s["x0"].shape)) for s in train + val], flush=True)
    base = make_model(a.kind, 80)
    models = {}
    for s in train + val:
        if s["n"] not in models: models[s["n"]] = make_model(a.kind, s["n"], shared=base)
    mask = circle(SIZE)[None, None]
    for K in (2, 4, 6): print(f"val before K={K}:", validate(models, val, K, mask), flush=True)
    params = list(base.dw.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    rng = np.random.default_rng(0)
    run = 0.0
    for it in range(1, a.steps + 1):
        s = train[rng.integers(len(train))]
        idx = rng.choice(s["x0"].shape[0], a.batch, replace=False)
        x0 = s["x0"][idx].to(dev); tg = s["target"][idx].to(dev)
        K = int(rng.choice([2, 4, 6], p=[0.25, 0.5, 0.25]))   # the weights must serve every smoothing level
        m = models[s["n"]]; m.K = K; m.dw.train(False)
        out = m(x0)["dc%d" % K]
        loss = F.l1_loss(zs(out, mask) * mask, zs(tg, mask) * mask)
        if not loss.requires_grad:   # CG stopped at once for this batch: nothing to learn from
            print("skip step", it, s["name"][-8:], "K", K, flush=True); continue
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if it > 1 else loss.item()
        if it % 25 == 0: print(f"step {it} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
        if it % 300 == 0 or it == a.steps:
            for K in (2, 4, 6): print(f"val K={K}:", validate(models, val, K, mask), flush=True)
            torch.save(models[80].state_dict(), a.out)
    print("saved", a.out)
