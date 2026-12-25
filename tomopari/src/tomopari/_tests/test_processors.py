from pathlib import Path

import numpy as np
import pytest
import torch
from skimage.filters import median
from skimage.morphology import disk

from tomopari._tests.phantom import CASES, GPU_MODES, reconstruct
from tomopari.processors.OPTProcessor import Aclass, median_filter_disk
from tomopari.processors.projector import CachedRadon

REFERENCE = Path(__file__).with_name("reference.npz")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("name", CASES)
def test_output_is_unchanged(name):
    if CASES[name][0] in GPU_MODES and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    expected = np.load(REFERENCE)[name]
    output = np.asarray(reconstruct(name), dtype=np.float32)

    assert output.shape == expected.shape
    # thread counts and CPU models change the last digits
    np.testing.assert_allclose(output, expected, rtol=0, atol=1e-4 * np.ptp(expected))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [31, 300])  # smaller and larger than one block of rows
def test_median_filter_matches_skimage(device, size):
    image = torch.randn(size, size, generator=torch.Generator().manual_seed(0))

    output = median_filter_disk(image.to(device)).cpu().numpy()

    np.testing.assert_array_equal(output, median(image.numpy(), disk(5)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("circle", [True, False])
@pytest.mark.parametrize("filter_name", ["ramp", None])
def test_cached_radon_matches_qbi_radon(device, circle, filter_name):
    from QBI_radon import Radon

    options = dict(thetas=np.linspace(0, 2 * np.pi, 7), circle=circle, filter_name=filter_name, device=device)
    image = torch.rand(2, 1, 48, 48, generator=torch.Generator().manual_seed(0)).to(device)
    original, cached = Radon(**options), CachedRadon(**options)

    for _ in range(2):  # the second call uses the stored grids
        sinogram = original(image)
        assert torch.equal(cached(image), sinogram)
        assert torch.equal(cached.filter_backprojection(sinogram), original.filter_backprojection(sinogram))


@pytest.mark.parametrize("half_rotation, last_angle", [(False, 2 * np.pi), (True, np.pi)])
def test_data_consistency_angles_follow_the_rotation(half_rotation, last_angle):
    options = {
        "number_projections": 10,
        "lambda": 0.5,
        "use_torch_radon": True,
        "use_scikit": False,
        "device": torch.device("cpu"),
        "iter_conjugate": 5,
        "is_half_rotation": half_rotation,
    }

    assert Aclass(options).angles[-1] == pytest.approx(last_angle)
