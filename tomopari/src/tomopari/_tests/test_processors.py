import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from skimage.filters import median
from skimage.morphology import disk

from tomopari._tests.phantom import CASES, GPU_MODES, reconstruct
from tomopari.processors import twist_batch
from tomopari.processors.functions_utils import shift_volume_one_axis_cv2
from tomopari.processors.OPTProcessor import Aclass, OPTProcessor, median_filter_disk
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
@pytest.mark.parametrize("cached", [True, False])  # False: the grids are too big to keep (large detectors)
def test_cached_radon_matches_qbi_radon(device, circle, filter_name, cached, monkeypatch):
    from QBI_radon import Radon

    monkeypatch.setattr("tomopari.processors.projector.MAX_GRID_BYTES", 2**30 if cached else 0)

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


def test_twist_in_processes_matches_one_slice_at_a_time():
    angles = np.linspace(0, 360, 20, endpoint=False)
    rng = np.random.default_rng(0)
    sinograms = rng.random((32, 20, 3)).astype(np.float32)

    volume = twist_batch.reconstruct_slices(sinograms, angles, True)

    for z in range(3):
        np.testing.assert_array_equal(volume[..., z], twist_batch.reconstruct_slice(sinograms[..., z], angles, True))


@pytest.mark.parametrize("size", [64, 256])
def test_preprocessing_of_a_slice_does_not_depend_on_the_batch(size):
    """The widget resizes and shifts whole batches; TwIST used to take one slice."""
    processor = OPTProcessor()
    processor.resize_val = size
    batch = np.random.default_rng(0).random((20, 128, 5)).astype(np.float32)  # (theta, Q, Z)

    def prepare(data):
        resized = processor.resize_batch(data).transpose(1, 0, 2)
        return shift_volume_one_axis_cv2(resized, 3.5, axis=0)

    expected = np.concatenate([prepare(batch[:, :, z : z + 1]) for z in range(5)], axis=2)

    # OpenCV rounds the last bit differently for some image widths
    np.testing.assert_allclose(prepare(batch), expected, rtol=0, atol=1e-6)


def test_twist_workers_do_not_run_the_main_script(tmp_path):
    """A napari script often has no ``__main__`` guard."""
    script = tmp_path / "no_guard.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parents[2])!r})\n"
        "open(sys.argv[1], 'a').write('run\\n')\n"
        "import numpy as np\n"
        "from tomopari.processors import twist_batch\n"
        "twist_batch.reconstruct_slices(np.ones((32, 20, 3), np.float32), np.linspace(0, 360, 20), True)\n"
    )

    subprocess.run([sys.executable, script, tmp_path / "runs.txt"], check=True, timeout=300)

    assert (tmp_path / "runs.txt").read_text() == "run\n"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("mode", [0, 2])  # FBP and ToMoDL on the GPU
def test_second_batch_does_not_depend_on_what_the_processor_kept(mode):
    """The grids and weights are kept between batches; a fresh processor must agree."""
    from tomopari._tests.phantom import ANGLES

    def processor():
        new = OPTProcessor()
        new.rec_process, new.iterations, new.theta = mode, 2, ANGLES
        return new

    batches = [np.repeat(sinogram_of(seed), 2, axis=2) for seed in (0, 1)]
    kept = processor()
    first, second = (kept.reconstruct(batch) for batch in batches)

    np.testing.assert_array_equal(first, processor().reconstruct(batches[0]))
    np.testing.assert_array_equal(second, processor().reconstruct(batches[1]))
    kept.release()
    assert not kept._kept


def sinogram_of(seed, size=128):
    from tomopari._tests.phantom import sinogram

    return sinogram(size) * (1 + 0.1 * seed)


def test_cpu_fbp_of_a_batch_equals_one_slice_at_a_time():
    angles = 20
    processor = OPTProcessor()
    processor.rec_process, processor.theta = 1, angles  # FBP CPU
    batch = np.random.default_rng(0).random((64, angles, 5)).astype(np.float32)

    together = processor.reconstruct(batch)
    alone = np.concatenate([processor.reconstruct(batch[..., z : z + 1]) for z in range(5)], axis=2)

    assert together.shape == (64, 64, 5)
    np.testing.assert_array_equal(together, alone)
