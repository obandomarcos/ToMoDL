"""The widget inside a napari viewer that is not shown."""

import time

import dask.array as da
import numpy as np
import pytest
from skimage.transform import radon

from tomopari._reconstruction_widget import Rec_modes, ReconstructionWidget, sinogram_batches
from tomopari._tests.phantom import sinogram
from tomopari.processors.functions_utils import pad_and_shift_detector, shift_volume_one_axis_cv2, to_absorbance


@pytest.fixture
def widget(qapp):
    napari = pytest.importorskip("napari")
    viewer = napari.Viewer(show=False)
    widget = ReconstructionWidget(viewer)
    yield widget
    viewer.close()


def add_input(widget, mode="basic", slices=2):
    """Add a (theta, Z, Q) stack and select it, as the two buttons do."""
    stack = np.repeat(sinogram()[..., 0].T[:, None, :], slices, axis=1)
    layer = widget.viewer.add_image(stack, name="input")
    picker = getattr(widget, f"choose_layer_widget_{mode}")
    picker.reset_choices()
    picker.image.value = layer
    getattr(widget, f"select_layer_{mode}")()
    return layer


def reconstruct(widget, qapp, mode="basic", timeout=120):
    button = getattr(widget, f"reconstruct_button_{mode}")
    button.click()
    end = time.time() + timeout
    while not button.isEnabled() and time.time() < end:
        qapp.processEvents()
        time.sleep(0.02)
    for _ in range(20):  # the result arrives after the button is enabled again
        qapp.processEvents()
        time.sleep(0.02)
    status = getattr(widget, f"run_status_{mode}").text()
    assert status.startswith("\u2713"), status
    return widget.viewer.layers[f"{mode}_input"].data


def test_reconstruct_without_a_layer_shows_a_message(widget):
    widget.reconstruct_button_basic.click()

    assert widget.run_status_basic.text() == "Select an image layer first"


def test_settings_chosen_before_the_layer_apply(widget, qapp):
    widget.reconbox_basic.combo.setCurrentIndex(Rec_modes.FBP_CPU.value)
    widget.compression_basic.combo.setCurrentText("HIGH")
    add_input(widget)

    output = reconstruct(widget, qapp)

    assert widget.h_basic.rec_process == Rec_modes.FBP_CPU.value
    assert output.shape == (2, 128, 128)
    assert output.dtype == np.uint16


def test_flat_field_leaves_the_input_layer_untouched(widget, qapp):
    widget.reconbox_advanced.combo.setCurrentIndex(Rec_modes.FBP_CPU.value)
    layer = add_input(widget, "advanced", slices=40)  # the flat field needs rows
    layer.data = layer.data + 1.0  # the correction takes a logarithm
    before = layer.data.copy()
    widget.flat_correction_advanced.sbox.setChecked(True)

    reconstruct(widget, qapp, "advanced")

    np.testing.assert_array_equal(layer.data, before)


@pytest.mark.parametrize("lazy", [False, True])
def test_batches_cover_the_slices_once(lazy):
    stack = np.arange(3 * 4 * 11, dtype=np.float32).reshape(3, 4, 11)
    source = da.from_array(stack, chunks=(1, 4, 11)) if lazy else stack

    batches = list(sinogram_batches(source, 1, 10, batch_size=4))

    assert [(z.start, z.stop) for z, _ in batches] == [(1, 5), (5, 9), (9, 10)]
    np.testing.assert_array_equal(np.concatenate([data for _, data in batches], axis=2), stack[:, :, 1:10])


def test_dropdowns_start_at_the_requested_values(widget):
    assert widget.reconbox_basic.text == "FBP GPU"
    assert widget.compression_basic.text == "LOW"
    assert widget.smoothingbox_basic.text == "MEDIUM"
    assert widget.orderbox_basic.text == "Vertical"
    assert widget.reconbox_advanced.text == "FBP GPU"
    assert widget.filterbox_advanced.text == "RAMP"
    assert widget.orderbox_advanced.text == "Vertical"


def disks(size=128):
    """Off-centre disks: a symmetric object is aligned even with wrong angles."""
    y, x = np.mgrid[:size, :size]
    image = np.zeros((size, size), np.float32)
    for row, column, radius, value in ((35, 70, 10, 1.0), (70, 35, 16, 0.5), (90, 80, 6, 2.0)):
        image[(y - row) ** 2 + (x - column) ** 2 <= radius**2] = value
    return image


def moved_stack(turn, shift):
    """(theta, Z, Q) projections of the disks, moved by ``shift`` detector pixels."""
    angles = np.linspace(0, turn, turn // 6, endpoint=False)
    projections = radon(disks(), angles, circle=True).astype(np.float32)[..., None]  # (Q, theta, 1)
    moved = shift_volume_one_axis_cv2(projections, shift, axis=0)
    return np.repeat(moved[..., 0].T[:, None, :], 2, axis=1)


@pytest.mark.parametrize("turn, shift", [(360, 4), (180, 4), (360, -17), (180, -17)])
def test_automatic_alignment_finds_the_axis(widget, qapp, turn, shift):
    """Projections moved by ``shift`` on the detector need a correction of ``-shift``."""
    layer = widget.viewer.add_image(moved_stack(turn, shift), name="input")
    widget.choose_layer_widget_basic.reset_choices()
    widget.choose_layer_widget_basic.image.value = layer
    widget.select_layer_basic()
    widget.compression_basic.combo.setCurrentText("HIGH")  # 128 px, no resize
    widget.reconbox_basic.combo.setCurrentIndex(Rec_modes.FBP_CPU.value)
    widget.is_half_rotation_basic.sbox.setChecked(turn == 180)
    widget.registerbox_basic.sbox.setChecked(True)

    reconstruct(widget, qapp)

    assert widget.alignbox_advanced.val == pytest.approx(-shift, abs=0.5)


def test_automatic_shift_is_in_pixels_of_the_resized_detector(widget, qapp):
    """Without "Clip to circle" the detector is resized to sqrt(2) times the size."""
    layer = widget.viewer.add_image(moved_stack(360, 8), name="input")
    widget.choose_layer_widget_advanced.reset_choices()
    widget.choose_layer_widget_advanced.image.value = layer
    widget.select_layer_advanced()
    widget.reconbox_advanced.combo.setCurrentIndex(Rec_modes.FBP_CPU.value)
    widget.resizebox_advanced.val = 64
    widget.clipcirclebox_advanced.sbox.setChecked(False)
    widget.registerbox_advanced.sbox.setChecked(True)

    reconstruct(widget, qapp, "advanced")

    assert widget.alignbox_advanced.val == pytest.approx(-8 * np.ceil(64 * np.sqrt(2)) / 128, abs=0.5)


@pytest.mark.parametrize("detector_axis", [0, 1])
def test_padded_shift_keeps_every_measured_pixel(detector_axis):
    batch = np.random.default_rng(0).random((20, 30, 3)).astype(np.float32)
    batch = np.moveaxis(batch, 1, detector_axis) if detector_axis == 0 else batch

    shifted = pad_and_shift_detector(batch, 4.0, detector_axis)

    assert shifted.shape[detector_axis] == batch.shape[detector_axis] + 8
    # a whole-pixel shift moves the data by 4 inside a detector that is 4 wider on each side
    inside = np.take(shifted, np.arange(8, 8 + batch.shape[detector_axis]), axis=detector_axis)
    np.testing.assert_allclose(inside, batch, atol=1e-6)


def test_absorbance_is_zero_at_the_flat_field_and_grows_as_light_is_lost():
    intensity = np.array([100.0, 50.0, 10.0, 120.0], np.float32)

    absorbance = to_absorbance(intensity, 100.0)

    np.testing.assert_allclose(absorbance, [0, np.log(2), np.log(10), 0], atol=1e-6)


def test_shifting_the_axis_widens_the_field_of_view(widget, qapp):
    widget.reconbox_advanced.combo.setCurrentIndex(Rec_modes.FBP_CPU.value)
    add_input(widget, "advanced")
    widget.manualalignbox_advanced.sbox.setChecked(True)
    widget.alignbox_advanced.val = 16

    output = reconstruct(widget, qapp, "advanced")

    assert output.shape == (2, 128, 128)
    # 128 detector pixels plus 16 on each side are shown in 128 pixels
    assert widget.viewer.layers["advanced_input"].scale[1] == pytest.approx(160 / 128)


def test_flat_field_reconstructs_the_absorbance(widget, qapp):
    widget.reconbox_advanced.combo.setCurrentIndex(Rec_modes.FBP_CPU.value)
    layer = add_input(widget, "advanced", slices=40)  # the flat field needs rows
    layer.data = layer.data + 1.0
    widget.flat_correction_advanced.sbox.setChecked(True)

    output = reconstruct(widget, qapp, "advanced")

    assert output.dtype == np.uint16 and output.max() > output.min()


def test_basic_alignment_keeps_the_whole_object(widget, qapp):
    layer = widget.viewer.add_image(moved_stack(360, 8), name="input")
    widget.choose_layer_widget_basic.reset_choices()
    widget.choose_layer_widget_basic.image.value = layer
    widget.select_layer_basic()
    widget.compression_basic.combo.setCurrentText("HIGH")
    widget.reconbox_basic.combo.setCurrentIndex(Rec_modes.FBP_CPU.value)
    widget.registerbox_basic.sbox.setChecked(True)

    output = reconstruct(widget, qapp)

    assert output.shape == (2, 128, 128)
    # 128 detector pixels plus the shift of 8 on each side are shown in 128 pixels
    assert widget.viewer.layers["basic_input"].scale[1] == pytest.approx(144 / 128, abs=0.02)
