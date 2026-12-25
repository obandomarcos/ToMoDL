"""The widget inside a napari viewer that is not shown."""

import time

import dask.array as da
import numpy as np
import pytest

from tomopari._reconstruction_widget import Rec_modes, ReconstructionWidget, sinogram_batches
from tomopari._tests.phantom import sinogram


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
