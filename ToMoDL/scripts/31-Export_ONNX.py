"""
Export the tomopari ToMoDL models to ONNX.

One .onnx file per checkpoint, holding the whole unrolled network: denoiser,
conjugate-gradient data consistency and the K iterations (an ONNX ``Loop``), so
the number of iterations is chosen when the model is run.

Model inputs
    x           (batch, 1, size, size) float32, z-scored ramp-filtered FBP
    angles      (n_angles,) float32, radians, used by data consistency:
                linspace(0, 2*pi, n_angles), or (0, pi) for half rotation
    iterations  int64 scalar, number of unrolled iterations K
    rhs_lambda  float32 scalar, lambda of the right-hand side. The checkpoint
                value is stored in the model metadata under "lambda".
Model output
    y           (batch, 1, size, size) float32, output of the last iteration

The U-Net (FAST mode) files need ``size`` to be a multiple of 16.

Usage (needs ``pip install onnx``):
    python 31-Export_ONNX.py [--output DIR]
"""

import argparse
import sys
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCE = Path(__file__).resolve().parents[2] / "tomopari" / "src"
sys.path.insert(0, str(SOURCE))

from tomopari.processors.OPTProcessor import dw  # noqa: E402
from tomopari.processors.unet import AttU_Net  # noqa: E402

CHECKPOINTS = {
    "tomodl100_state_dict.ckpt": "resnet",
    "tomodl500_sd.ckpt": "resnet",
    "tomodl128_Unet_sd.ckpt": "U-Net",
    "tomodl256_Unet_sd.ckpt": "U-Net",
    "tomodl512_Unet_sd.ckpt": "U-Net",
}

RESNET_OPTIONS = {
    "number_layers": 8,
    "kernel_size": 3,
    "features": 64,
    "in_channels": 1,
    "out_channels": 1,
    "stride": 1,
    "use_batch_norm": True,
    "init_method": "xavier",
}


class Unrolled(nn.Module):
    """``OPTProcessor.ToMoDL`` written so that it can be scripted and exported.

    The projector is the one of ``QBI_radon.Radon`` (circle=True, no filter),
    applied to ``chunk`` angles per GridSample instead of one angle at a time.
    """

    def __init__(self, denoiser, lam, iter_conjugate=5, chunk=16):
        super().__init__()
        self.denoiser = denoiser
        self.iter_conjugate = iter_conjugate
        self.chunk = chunk
        self.register_buffer("lam", torch.tensor(float(lam)))

    def normal_operator(self, img, cos, sin):
        """(A^T A + lambda I) img, with A the Radon transform."""
        batch, size = img.shape[0], img.shape[3]
        n = cos.shape[0]
        line = torch.linspace(-1.0, 1.0, size, dtype=torch.float32, device=img.device)
        gx = line.unsqueeze(0).expand(size, size)
        gy = line.unsqueeze(1).expand(size, size)
        cos = cos.reshape(n, 1, 1)
        sin = sin.reshape(n, 1, 1)

        # forward projection: the batch goes in the channel dimension
        channels = img.reshape(1, batch, size, size)
        projections = []
        for start in range(0, n, self.chunk):
            c, s = cos[start : start + self.chunk], sin[start : start + self.chunk]
            grid = torch.stack((c * gx + s * gy, c * gy - s * gx), dim=3)
            rotated = F.grid_sample(
                channels.expand(c.shape[0], batch, size, size),
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            projections.append(rotated.sum(2))
        sinogram = torch.cat(projections, dim=0).permute(1, 2, 0) / size  # (batch, size, n)

        # backprojection: each angle samples its own column of the sinogram
        columns = sinogram.permute(2, 0, 1).unsqueeze(3)  # (n, batch, size, 1)
        out = torch.zeros((batch, size, size), dtype=img.dtype, device=img.device)
        for start in range(0, n, self.chunk):
            c, s = cos[start : start + self.chunk], sin[start : start + self.chunk]
            t = gx * c - gy * s
            grid = torch.stack((torch.zeros_like(t), t), dim=3)
            out = out + F.grid_sample(
                columns[start : start + self.chunk], grid, mode="bilinear", padding_mode="zeros", align_corners=True
            ).sum(0)

        out = out.unsqueeze(1) * ((gx * gx + gy * gy) <= 1.0).to(img.dtype)
        out = out * (3.141592653589793 / (2 * n)) * (3.141592653589793 / n)
        return out + self.lam * img

    def forward(self, x, angles, iterations, rhs_lambda):
        cos, sin = torch.cos(angles), torch.sin(angles)
        dc = x
        for _ in range(int(iterations)):
            rhs = x / rhs_lambda + self.denoiser(dc)
            # conjugate gradients on the whole batch
            dc = torch.zeros_like(rhs)
            r = rhs
            p = rhs
            rtr = torch.sum(r * r)
            i = 0
            while i < self.iter_conjugate and bool(rtr >= 1e-4):
                ap = self.normal_operator(p, cos, sin)
                alpha = rtr / torch.sum(p * ap)
                dc = dc + alpha * p
                r = r - alpha * ap
                rtr_new = torch.sum(r * r)
                p = r + (rtr_new / rtr) * p
                rtr = rtr_new
                i += 1
        return dc


def export(checkpoint, kind, output_dir):
    """Export one checkpoint and return the path of the .onnx file."""
    state = torch.load(SOURCE / "tomopari" / "processors" / checkpoint, map_location="cpu", weights_only=True)
    denoiser = dw(dict(RESNET_OPTIONS)) if kind == "resnet" else AttU_Net()
    denoiser.load_state_dict({k[len("dw.") :]: v for k, v in state.items() if k.startswith("dw.")}, strict=True)
    denoiser.cpu().eval()
    lam = state["lam"].item()

    path = output_dir / (Path(checkpoint).stem + ".onnx")
    example = torch.zeros(1, 1, 64, 64)
    with torch.no_grad():
        model = torch.jit.script(Unrolled(torch.jit.trace(denoiser, example), lam))
        # the TorchScript exporter keeps the Python loops as ONNX Loop nodes
        torch.onnx.export(
            model,
            (example, torch.linspace(0, 6.283185307, 8), torch.tensor(2), torch.tensor(lam)),
            str(path),
            input_names=["x", "angles", "iterations", "rhs_lambda"],
            output_names=["y"],
            dynamic_axes={
                "x": {0: "batch", 2: "size", 3: "size"},
                "y": {0: "batch", 2: "size", 3: "size"},
                "angles": {0: "n_angles"},
            },
            opset_version=17,
            dynamo=False,
        )

    exported = onnx.load(str(path))
    onnx.helper.set_model_props(exported, {"lambda": repr(lam), "denoiser": kind})
    onnx.checker.check_model(exported)
    onnx.save(exported, str(path))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the ToMoDL checkpoints to ONNX.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "onnx_models")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    for checkpoint, kind in CHECKPOINTS.items():
        path = export(checkpoint, kind, args.output)
        print(f"{checkpoint} -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
