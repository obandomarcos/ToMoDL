"""
Faster drop-in version of the QBI-Radon projector.

``QBI_radon.Radon`` rebuilds the rotation grid of every angle, and copies it to
the device, each time it is called. The conjugate-gradient data-consistency step
calls it many times on images of the same size, so here the grids are built once
and kept. The arithmetic is the same, so the results are bit-identical.
"""

import torch
import torch.nn.functional as F
from QBI_radon import Radon
from QBI_radon.utils import fourier_filter

# Largest set of grids kept in memory; above this the grids are not cached.
MAX_GRID_BYTES = 2**30
# A set of grids may also use at most this fraction of the free GPU memory.
MAX_FREE_FRACTION = 0.125


class CachedRadon(Radon):
    """``QBI_radon.Radon`` that keeps its sampling grids between calls.

    The grids stay until ``clear_cache`` is called or the object is freed.
    """

    def _fits_in_cache(self, size):
        # one (size, size, 2) float32 grid per angle
        needed = self.n_angles * size * size * 8
        if needed > MAX_GRID_BYTES:
            return False
        if torch.device(self.device).type != "cuda":
            return True
        return needed <= MAX_FREE_FRACTION * torch.cuda.mem_get_info(torch.device(self.device))[0]

    def clear_cache(self):
        """Free the cached grids."""
        for name in ("_forward_cache", "_backward_cache", "_forward_size", "_backward_size", "_outside_circle"):
            self.__dict__.pop(name, None)

    def _forward_grids(self, size):
        """One grid per angle: kept in memory when they fit, else made one at a time."""
        if self._fits_in_cache(size) or getattr(self, "_forward_size", None) == size:
            if getattr(self, "_forward_size", None) != size:
                self._forward_cache = list(self._make_forward_grids(size))
                self._forward_size = size
            return self._forward_cache
        return self._make_forward_grids(size)

    def _make_forward_grids(self, size):
        for cos_al, sin_al in zip(self.thetas.cos(), self.thetas.sin()):
            theta = torch.tensor([[cos_al, sin_al, 0], [-sin_al, cos_al, 0]], dtype=torch.float32)
            yield F.affine_grid(theta.unsqueeze(0).to(self.device), torch.Size([1, 1, size, size]), align_corners=True)

    def _backward_grids(self, det_count):
        if self._fits_in_cache(det_count) or getattr(self, "_backward_size", None) == det_count:
            if getattr(self, "_backward_size", None) != det_count:
                self._backward_cache = list(self._make_backward_grids(det_count))
                self._backward_size = det_count
            return self._backward_cache
        return self._make_backward_grids(det_count)

    def _make_backward_grids(self, det_count):
        """Sampling grids of the backprojection, computed on the device.

        The products and the difference are separate operations of float32
        numbers, so the grids are the same as when they are computed on the CPU.
        """
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, det_count), torch.linspace(-1, 1, det_count), indexing="ij"
        )
        self._outside_circle = ~((grid_x**2 + grid_y**2) <= self.ratio_circle**2).to(self.device)
        grid_x, grid_y = grid_x.to(self.device), grid_y.to(self.device)
        for cos_al, sin_al, y_column in zip(
            self.thetas.cos().flatten().tolist(),
            self.thetas.sin().flatten().tolist(),
            torch.linspace(-1, 1, self.n_angles).tolist(),
        ):
            tgrid = (grid_x * cos_al - grid_y * sin_al).unsqueeze(0).unsqueeze(-1)
            yield torch.cat((torch.ones_like(tgrid) * y_column, tgrid), dim=-1)

    @torch.no_grad()
    def forward(self, image):
        """Radon transform of (B, 1, H, H) images -> (B, 1, H, angles)."""
        batch_size, _, size, _ = image.shape
        if not self.circle:
            return super().forward(image)

        rotated = [
            F.grid_sample(image, grid.expand(batch_size, -1, -1, -1), align_corners=True).sum(2)
            for grid in self._forward_grids(size)
        ]
        return torch.stack(rotated, dim=2).permute(0, 1, 3, 2)

    @torch.no_grad()
    def filter_backprojection(self, sinogram):
        """(Filtered) backprojection of (B, 1, D, angles) sinograms."""
        batch_size, _, det_count, _ = sinogram.shape
        if self.filter_name is not None:
            padded_size = max(64, int(2 ** (2 * torch.tensor(det_count)).float().log2().ceil()))
            fourier = fourier_filter(name=self.filter_name, size=padded_size, device=self.device)
            padded = F.pad(sinogram, [0, 0, 0, padded_size - det_count], mode="constant", value=0)
            projection = torch.fft.fft(padded, dim=2) * fourier[:, None]
            sinogram = torch.real(torch.fft.ifft(projection, dim=2))[:, :, :det_count, :]

        reconstructed = torch.zeros((batch_size, 1, det_count, det_count), device=self.device)
        for grid in self._backward_grids(det_count):
            reconstructed += F.grid_sample(
                sinogram,
                grid.expand(batch_size, -1, -1, -1),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )

        reconstructed[self._outside_circle.expand(batch_size, 1, det_count, det_count)] = 0.0
        reconstructed = reconstructed * torch.pi / (2 * self.n_angles)

        if not self.circle:
            output_size = int(torch.floor(torch.tensor(det_count / (2**0.5))))
            start = (det_count - output_size) // 2
            reconstructed = reconstructed[:, :, start : start + output_size, start : start + output_size]

        return reconstructed
