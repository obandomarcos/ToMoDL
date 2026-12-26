"""
Tomographic preprocessing and fast reconstruction utilities.

This module provides helper functions for optical/CT tomographic workflows,
including:

• Flat-field estimation from corner/background regions
• Sinogram resizing for memory-efficient reconstruction
• Automatic rotation-axis alignment from the Fourier transform of the sinogram
• Sinogram shifting and image normalization utilities

These functions support 2D and 3D sinograms in multiple axis orderings, and are
designed to integrate with PyTorch-based reconstruction pipelines.

Dependencies:
    • NumPy
    • SciPy (ndimage)
    • scikit-image (resize)
    • PyTorch
"""

from functools import reduce

import numpy as np

import cv2
from scipy.ndimage import gaussian_filter1d
import dask.array as da
import scipy.ndimage as ndi
import torch


def flat_field_estimate(img, ratio_corners=0.03):
    """Estimate a flat-field (background) intensity from image corners.

    The function extracts several small corner and side regions from the image
    and computes their mean intensities, rejecting outliers before averaging.
    This is useful for correcting illumination inhomogeneities in tomography
    projections.

    Args:
        img (ndarray): Input 2D image.
        ratio_corners (float): Fraction of the image size used to define
            corner-region width. Default is 0.03 (3%).

    Returns:
        float: Estimated flat-field/background intensity.
    """
    height, width = img.shape
    # get corner size as 2% of the  dimension
    corner_size = int(min(height, width) * ratio_corners)

    # Extract the four corner regions (top-left, top-right, bottom-left, bottom-right)
    top_left = img[:corner_size, :corner_size]
    top_right = img[:corner_size, -corner_size:]
    bottom_left = img[-corner_size:, :corner_size]
    bottom_right = img[-corner_size:, -corner_size:]
    middle_left = img[height // 2 - corner_size // 2 : height // 2 + corner_size // 2, :corner_size]
    middle_right = img[height // 2 - corner_size // 2 : height // 2 + corner_size // 2, -corner_size:]
    corner_means = np.array(
        [
            top_left.mean(),
            top_right.mean(),
            bottom_left.mean(),
            bottom_right.mean(),
            middle_left.mean(),
            middle_right.mean(),
        ]
    )
    valid_corners = corner_means[
        (corner_means > np.percentile(corner_means, 10)) & (corner_means < np.percentile(corner_means, 90))
    ]
    flat_field_estimate = valid_corners.mean()

    return flat_field_estimate


def resize_sino(
    sinogram_volume: np.ndarray, order_mode: int = 0, resize_val: int = 100, clip_to_circle: bool = False
) -> np.ndarray:
    """Resize sinograms using OpenCV"""

    if isinstance(sinogram_volume, da.Array):
        sinogram_volume = sinogram_volume.compute()

    # Determine shapes and order
    if order_mode == 0:  # (theta, detector, Z)
        theta, Q, Z = sinogram_volume.shape
        vertical_order = True
    elif order_mode == 1:  # (detector, theta, Z)
        Q, theta, Z = sinogram_volume.shape
        vertical_order = False
    else:
        raise ValueError("order_mode must be 0 or 1")

    # Target detector size
    if clip_to_circle:
        target_detector_size = int(resize_val)
    else:
        target_detector_size = int(np.ceil(resize_val * np.sqrt(2.0)))

    # No resize needed
    if Q == target_detector_size:
        return np.ascontiguousarray(sinogram_volume, dtype=np.float32)

    # ------------------------------------------------------------------
    # Put detector axis first: (detector, theta, Z)
    # ------------------------------------------------------------------
    if vertical_order:
        detector_first = np.moveaxis(sinogram_volume, 1, 0)  # (Q, theta, Z)
    else:
        detector_first = sinogram_volume

    detector_size, theta, Z = detector_first.shape  # batch_size here is Z

    # ------------------------------------------------------------------
    # Reshape for efficient cv2.resize: (detector, theta * Z)
    # ------------------------------------------------------------------
    resize_input = np.ascontiguousarray(detector_first.reshape(detector_size, theta * Z))

    # Choose interpolation
    interpolation = cv2.INTER_AREA if target_detector_size < detector_size else cv2.INTER_LINEAR

    # Resize
    resized_2d = cv2.resize(
        resize_input, dsize=(theta * Z, target_detector_size), interpolation=interpolation  # (width, height)
    )

    # Reshape back
    resized = resized_2d.reshape(target_detector_size, theta, Z)

    # ------------------------------------------------------------------
    # Restore original order if needed
    # ------------------------------------------------------------------
    if vertical_order:
        resized = np.moveaxis(resized, 0, 1)  # back to (theta, detector, Z)

    return np.ascontiguousarray(resized, dtype=np.float32)


def find_center_shift(
    sinogram: np.ndarray,
    resize_shape=None,
    bar_thread=None,
    half_rotation=False,
    order_mode=0,
    device="cpu",
):
    """Find the detector shift that puts the rotation axis in the middle.

    Half a turn completed with its own mirror image gives a full turn. For a
    centred axis, the Fourier transform of that full turn is empty where the
    angular frequency exceeds (object radius) x (detector frequency). The shift
    that leaves the least energy there is returned, following:

        Vo et al., "Reliable method for calculating the center of rotation in
        parallel-beam tomography," Optics Express (2014).

    Args:
        sinogram (ndarray): 3D sinogram, (theta, detector, z) if order_mode is 0
            and (detector, theta, z) if it is 1.
        resize_shape (int or None): Detector size the sinogram is resized to
            before the shift is applied; None if it is not resized.
        bar_thread: Optional progress-bar object with `.start()`, `.run()`.
        half_rotation (bool): True if the projections cover 180 degrees, False
            if they cover 360 degrees. Of a full turn, the first half is used.
        order_mode (int): Sinogram dimension ordering.
        device: Torch device.

    Returns:
        tuple: the sinogram, unchanged, and the shift in pixels of the (resized)
        detector. Positive values shift toward larger indices.
    """
    theta_axis, q_axis = (0, 1) if order_mode == 0 else (1, 0)
    theta, Q, Z = sinogram.shape[theta_axis], sinogram.shape[q_axis], sinogram.shape[2]
    half = theta if half_rotation else (theta + 1) // 2

    # up to 32 rows from the middle of the stack, of which the 6 with most structure
    rows = np.unique(np.linspace(0.1 * (Z - 1), 0.9 * (Z - 1), 32).round().astype(int))
    sample = np.asarray(sinogram[:, :, rows], dtype=np.float32)
    sample = np.moveaxis(sample, (theta_axis, q_axis), (0, 1))[:half]
    width = min(Q, 512)
    if width < Q:
        flat = np.moveaxis(sample, 1, 0).reshape(Q, -1)
        flat = cv2.resize(flat, (flat.shape[1], width), interpolation=cv2.INTER_AREA)
        sample = np.moveaxis(flat.reshape(width, half, -1), 0, 1)
    # remove the smooth background (illumination), which does not rotate with the object
    sample = sample - gaussian_filter1d(sample, width / 40, axis=1, mode="nearest")
    structure = sample.std(axis=(0, 1)) / (np.abs(np.diff(sample, axis=1)).mean(axis=(0, 1)) + 1e-12)
    sample = sample[:, :, np.argsort(structure)[::-1][:6]]

    max_shift = int(0.2 * width)
    padded = width + 2 * max_shift
    rows_first = torch.from_numpy(np.ascontiguousarray(sample.transpose(2, 0, 1))).to(device)
    spectrum = torch.fft.rfft(torch.nn.functional.pad(rows_first, (max_shift, max_shift)))
    frequency = torch.fft.rfftfreq(padded, device=device)
    angular = torch.fft.fftfreq(2 * half, 1 / (2 * half), device=device)[:, None]
    detector = 2 * np.pi * torch.fft.fftfreq(padded, device=device)[None, :]
    impossible = angular.abs() > (width / 2) * detector.abs() + 2

    def energy(shift):
        moved = torch.fft.irfft(spectrum * torch.exp(-2j * np.pi * float(shift) * frequency), n=padded)
        magnitude = torch.fft.fft2(torch.cat([moved, moved.flip(-1)], dim=1)).abs()
        return float(magnitude[:, impossible].mean() / magnitude.mean())

    coarse = np.arange(-max_shift, max_shift + 1, 2 if width > 256 else 1)
    if bar_thread is not None:
        bar_thread.start()
        bar_thread.max = len(coarse)
        bar_thread.value = 0
        bar_thread.run()
    energies = []
    for i, shift in enumerate(coarse):
        energies.append(energy(shift))
        if bar_thread is not None:
            bar_thread.value = i + 1
            bar_thread.run()
    best = coarse[int(np.argmin(energies))]
    fine = np.arange(best - 2, best + 2.01, 0.25)
    best = fine[int(np.argmin([energy(shift) for shift in fine]))]

    if bar_thread is not None:
        bar_thread.value = 0
        bar_thread.run()
    final_shift = float(best) * (resize_shape or Q) / width
    print("final shift: ", final_shift)
    return sinogram, final_shift


def shift_volume_one_axis_cv2(
    source: np.ndarray,
    shift_value: float,
    axis: int,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    Shift a 3D volume along axis 0 or axis 1.

    Parameters
    ----------
    source:
        Volume with shape (D, H, W).
    shift_value:
        Positive values shift toward larger indices.
    axis:
        0 shifts along D.
        1 shifts along H.
    """
    if source.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {source.shape}")

    original_dtype = source.dtype

    if axis == 0:
        # (D, H, W) -> (D, H*W)
        image_2d = np.ascontiguousarray(source.reshape(source.shape[0], -1))

        shifted_2d = _shift_2d_vertical(
            image_2d,
            shift_value,
            interpolation,
        )

        result = shifted_2d.reshape(source.shape)
        
    elif axis == 1:
        # Move H to the first dimension:
        # (D, H, W) -> (H, D, W) -> (H, D*W)
        transposed = source.transpose(1, 0, 2)
        image_2d = np.ascontiguousarray(transposed.reshape(source.shape[1], -1))

        shifted_2d = _shift_2d_vertical(
            image_2d,
            shift_value,
            interpolation,
        )

        # (H, D*W) -> (H, D, W) -> (D, H, W)
        result = shifted_2d.reshape(
            source.shape[1],
            source.shape[0],
            source.shape[2],
        ).transpose(1, 0, 2)

    else:
        raise ValueError("This function currently supports axis 0 or axis 1.")

    return result.astype(original_dtype, copy=False)


def _shift_2d_vertical(
    image: np.ndarray,
    shift_value: float,
    interpolation: int,
) -> np.ndarray:
    height, width = image.shape

    transform = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, shift_value],
        ],
        dtype=np.float32,
    )

    return cv2.warpAffine(
        image,
        transform,
        dsize=(width, height),
        flags=interpolation,
        borderMode=cv2.BORDER_REPLICATE,
    )


def pad_and_shift_detector(source: np.ndarray, shift_value: float, detector_axis: int) -> np.ndarray:
    """Shift the detector axis of a 3D batch without cutting anything off.

    ``shift_volume_one_axis_cv2`` slides the sinogram and repeats the border, so
    the data that leaves the detector on one side is lost and the other side is
    filled with copies of the last pixel. Here the border is repeated first, by
    ``ceil(abs(shift_value))`` pixels on both sides, and the shifted array keeps
    that width: the rotation axis ends up in the middle of the wider detector and
    every measured pixel is still there.

    Args:
        source: batch with the detector on ``detector_axis`` (0 or 1).
        shift_value: pixels of this detector; positive moves toward larger indices.
        detector_axis: 0 for (detector, theta, Z), 1 for (theta, detector, Z).

    Returns:
        float32 array, ``2 * ceil(abs(shift_value))`` pixels wider on ``detector_axis``.
    """
    pad = int(np.ceil(abs(shift_value)))
    widths = [(0, 0)] * 3
    widths[detector_axis] = (pad, pad)
    padded = np.pad(source, widths, mode="edge")
    return np.ascontiguousarray(shift_volume_one_axis_cv2(padded, shift_value, axis=detector_axis), dtype=np.float32)


def to_absorbance(source: np.ndarray, flat_field: float) -> np.ndarray:
    """Line integrals of a transmission image: ``-log(I / flat_field)``.

    Filtered backprojection assumes the projections are sums of the object's
    density along the rays. A bright-field image is the exponential of that sum.
    Pixels at or above the flat field give zero, and the logarithm is capped for
    dark pixels so that a dead pixel cannot dominate.
    """
    if not np.isfinite(flat_field) or flat_field <= 0:  # the estimate fails on stacks of few rows
        flat_field = np.percentile(source, 99)
    ratio = np.clip(source / flat_field, 1e-3, 1.0)
    return -np.log(ratio, dtype=np.float32)
