"""
Reconstruct slices with the ONNX models written by 31-Export_ONNX.py.

The network runs in ONNX Runtime. The steps around it (detector resize, ramp
filter, backprojection, intensity renormalization) are the ones of tomopari, so
this script still needs torch and QBI-Radon.

Usage (needs ``pip install onnxruntime-gpu``, or ``onnxruntime`` without a GPU):
    python 32-Run_ONNX.py PROJECTIONS_DIR [--size 512] [--iterations 4] [--fast]
                          [--slices 1000 1016] [--half-rotation] [--compare]

PROJECTIONS_DIR holds one TIFF per angle, named ``..._<number>.tif``.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import torch

SOURCE = Path(__file__).resolve().parents[2] / "tomopari" / "src"
sys.path.insert(0, str(SOURCE))

import onnxruntime as ort  # noqa: E402
from QBI_radon import Radon, ramp_filter_torch  # noqa: E402
from tomopari.processors.OPTProcessor import (  # noqa: E402
    OPTProcessor,
    Rec_Modes,
    mean_std_median_filter,
    normalize_images_zscore,
)


def load_sinograms(folder, first, last):
    """Rows ``first:last`` of every projection, as (theta, Q, Z) float32."""
    files = sorted(folder.glob("*.tif"), key=lambda p: int(p.stem.split("_")[-1]))
    if not files:
        raise SystemExit(f"no .tif file in {folder}")
    stack = np.stack([tifffile.imread(f)[first:last] for f in files])  # (theta, Z, Q)
    return np.moveaxis(stack, 1, 2).astype(np.float32)


def open_session(model_dir, fast, size, on_cpu):
    """Session for the checkpoint that tomopari would use at this size."""
    name = OPTProcessor()._checkpoint_name("U-Net" if fast else "resnet", size, on_cpu)
    path = model_dir / (Path(name).stem + ".onnx")
    if not path.exists():
        raise SystemExit(f"{path} is missing: run 31-Export_ONNX.py first")

    providers = ["CPUExecutionProvider"]
    if not on_cpu:
        ort.preload_dlls()  # use the CUDA libraries installed with torch
        # the default arena doubles in size and runs out of memory at 1024 px
        providers.insert(0, ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}))
    session = ort.InferenceSession(str(path), providers=providers)
    if not on_cpu and session.get_providers()[0] != "CUDAExecutionProvider":
        print("warning: ONNX Runtime could not use the GPU, running on the CPU")
    return session


def reconstruct(session, sinogram, iterations, half_rotation, fast, device):
    """(Q, theta, Z) sinogram -> (Q, Q, Z) volume, as ``OPTProcessor._deep_iradon``."""
    size, n_angles, _ = sinogram.shape
    span = np.pi if half_rotation else 2 * np.pi
    on_cpu = device == "cpu"

    radon = Radon(
        np.linspace(0, span, n_angles, endpoint=False),
        circle=True,
        ratio_circle=1,
        filter_name=None,
        device=device,
    )
    sino = torch.from_numpy(np.ascontiguousarray(sinogram.transpose(2, 0, 1))[:, None]).to(device)
    fbp = radon.filter_backprojection(ramp_filter_torch(sino, device=device))
    mean, std = mean_std_median_filter(fbp)

    lam = float(session.get_modelmeta().custom_metadata_map["lambda"])
    if not fast and not on_cpu and size > 256:  # same rescale as tomopari
        lam *= size / 512

    output = session.run(
        ["y"],
        {
            "x": normalize_images_zscore(fbp).cpu().numpy(),
            "angles": np.linspace(0, span, n_angles, endpoint=True).astype(np.float32),
            "iterations": np.array(iterations, dtype=np.int64),
            "rhs_lambda": np.array(lam, dtype=np.float32),
        },
    )[0]

    output = normalize_images_zscore(torch.from_numpy(output))
    output = output * torch.from_numpy(std)[:, None, None] + torch.from_numpy(mean)[:, None, None]
    return output.numpy()[:, 0].transpose(1, 2, 0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="ToMoDL reconstruction with ONNX Runtime.")
    parser.add_argument("projections", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent / "onnx_models")
    parser.add_argument("--output", type=Path, default=Path("reconstruction_onnx.tif"))
    parser.add_argument("--size", type=int, default=512, help="detector width of the reconstruction")
    parser.add_argument("--iterations", type=int, default=4, help="unrolled iterations K")
    parser.add_argument("--batch", type=int, default=8, help="slices per model call")
    parser.add_argument("--slices", type=int, nargs=2, default=(1000, 1016), metavar=("FIRST", "LAST"))
    parser.add_argument("--fast", action="store_true", help="U-Net denoiser (FAST mode)")
    parser.add_argument("--half-rotation", action="store_true", help="projections cover 180 degrees")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--compare", action="store_true", help="also run PyTorch and print the difference")
    args = parser.parse_args()

    if args.fast and args.size % 16:
        raise SystemExit("--fast needs a --size that is a multiple of 16")
    on_cpu = args.cpu or not torch.cuda.is_available()
    device = "cpu" if on_cpu else "cuda"

    sinograms = load_sinograms(args.projections, *args.slices)
    processor = OPTProcessor()
    processor.resize_val = args.size
    processor.order_mode = 0  # (theta, Q, Z)
    processor.theta = sinograms.shape[0]
    processor.iterations = args.iterations
    processor.is_half_rotation = args.half_rotation
    modes = (Rec_Modes.UNET_CPU, Rec_Modes.UNET_GPU) if args.fast else (Rec_Modes.TOMODL_CPU, Rec_Modes.TOMODL_GPU)
    processor.rec_process = modes[0 if on_cpu else 1].value

    session = open_session(args.models, args.fast, args.size, on_cpu)

    volumes, references, onnx_time, torch_time = [], [], 0.0, 0.0
    n_slices = sinograms.shape[2]
    for start in range(0, n_slices, args.batch):
        batch = processor.resize_batch(sinograms[:, :, start : start + args.batch])
        batch = np.ascontiguousarray(batch.transpose(1, 0, 2))  # (Q, theta, Z)

        began = time.perf_counter()
        volumes.append(reconstruct(session, batch, args.iterations, args.half_rotation, args.fast, device))
        onnx_time += time.perf_counter() - began

        if args.compare:
            began = time.perf_counter()
            references.append(processor.reconstruct(batch))
            torch_time += time.perf_counter() - began
            torch.cuda.empty_cache()  # leave the memory to ONNX Runtime

    volume = np.concatenate(volumes, axis=2)
    tifffile.imwrite(args.output, np.moveaxis(volume, 2, 0))
    print(f"{n_slices} slices, {onnx_time / n_slices * 1000:.0f} ms/slice with ONNX -> {args.output}")

    if args.compare:
        reference = np.concatenate(references, axis=2)
        error = np.abs(volume - reference) / (reference.max() - reference.min())
        print(f"PyTorch: {torch_time / n_slices * 1000:.0f} ms/slice")
        print(f"ONNX - PyTorch, fraction of intensity range: mean {error.mean():.1e}, max {error.max():.1e}")


if __name__ == "__main__":
    main()
