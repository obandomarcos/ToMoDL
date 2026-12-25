"""
TwIST reconstruction of several slices at once, one process per slice.

The slices are independent. Each worker process uses one math-library thread:
left alone, one slice starts a thread per core and they slow each other down.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
from skimage.transform import iradon, radon

from .alternating import TwIST, TVdenoise, TVnorm

WORKERS = max(1, min(16, (os.cpu_count() or 1) // 2))
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_pool = None


def reconstruct_slice(sinogram, angles, circle):
    """(detector, angle) sinogram -> (detector, detector) image."""

    def A(image):
        return radon(image, angles, circle=circle)

    def AT(sino):
        return iradon(sino, angles, circle=circle)

    options = {
        "LAMBDA": 1e-4,
        "TOLERANCEA": 1e-4,
        "STOPCRITERION": 1,
        "VERBOSE": 1,
        "INITIALIZATION": 0,
        "MAXITERA": 10000,
        "GPU": 0,
        "PSI": lambda x, th: TVdenoise(x, 2 / th, 3),
        "PHI": TVnorm,  # penalty function, to compute the objective
    }
    return TwIST(sinogram, A, AT, 0.01, options, true_img=AT(sinogram))[0]


def _map_in_processes(slices, angles, circle):
    """``reconstruct_slice`` for every slice in the worker processes."""
    global _pool
    saved = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    os.environ.update({name: "1" for name in _THREAD_VARIABLES})  # for processes started now
    try:
        if _pool is None:
            # forkserver imports tomopari (torch, napari) once and forks the
            # workers from it, so they share that memory
            method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
            context = multiprocessing.get_context(method)
            if method == "forkserver":
                context.set_forkserver_preload([__name__])
            _pool = ProcessPoolExecutor(WORKERS, mp_context=context)
        results = _pool.map(reconstruct_slice, slices, [angles] * len(slices), [circle] * len(slices))
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return list(results)


def reconstruct_slices(sinograms, angles, circle):
    """(detector, angle, slices) sinograms -> (detector, detector, slices) volume."""
    global _pool
    slices = [sinograms[..., z] for z in range(sinograms.shape[2])]
    images = None
    if len(slices) > 1 and WORKERS > 1:
        try:
            images = _map_in_processes(slices, angles, circle)
        except BrokenProcessPool:
            # e.g. a script without an ``if __name__ == "__main__"`` guard
            print("TwIST worker processes could not start: reconstructing one slice at a time")
            _pool = None
    if images is None:
        images = [reconstruct_slice(s, angles, circle) for s in slices]
    return np.stack(images, axis=-1)
