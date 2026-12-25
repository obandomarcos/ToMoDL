"""Synthetic input shared by the tests and ``make_reference.py``."""

import numpy as np
from skimage.data import shepp_logan_phantom
from skimage.transform import radon, resize

ANGLES = 40

# name -> (Rec_Modes value, iterations, detector size)
CASES = {
    "fbp_cpu": (1, 0, 128),
    "tomodl_cpu": (3, 2, 128),
    "unet_cpu": (5, 2, 128),
    "fbp_gpu": (0, 0, 128),
    "tomodl_gpu": (2, 2, 128),
    "tomodl_gpu_rescaled_lambda": (2, 2, 264),  # over 256 px
    "unet_gpu": (4, 2, 128),
}
GPU_MODES = {0, 2, 4}


def sinogram(size=128):
    """(detector, angle, 1) float32 sinogram of the phantom over 360 degrees."""
    image = resize(shepp_logan_phantom(), (size, size), anti_aliasing=True)
    angles = np.linspace(0, 360, ANGLES, endpoint=False)
    return radon(image, angles, circle=True).astype(np.float32)[..., None]


def reconstruct(name, half_rotation=False):
    """Run one case through ``OPTProcessor`` as the widget does."""
    from tomopari.processors.OPTProcessor import OPTProcessor

    mode, iterations, size = CASES[name]
    processor = OPTProcessor()
    processor.rec_process = mode
    processor.iterations = iterations
    processor.theta = ANGLES
    processor.is_half_rotation = half_rotation
    return processor.reconstruct(sinogram(size))
