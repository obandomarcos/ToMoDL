"""
Graphical reconstruction widget for OPT/CT tomography inside Napari.

This module defines a full-featured Qt-based reconstruction interface for
Optical Projection Tomography (OPT), including:

• Basic and advanced reconstruction modes
• GPU/CPU Filtered Backprojection (FBP)
• TwIST, UNet, and ToMoDL deep-learning reconstruction
• Automatic and manual rotation-axis alignment
• Flat-field correction
• Slice-based, volume-based, and batch reconstruction
• Real-time progress updates via QThread
• Napari layer management for visualization

The widget integrates with `OPTProcessor` to perform reconstruction and with
the Napari viewer for displaying 2D/3D volumes.

Authors:
    Marcos Obando
    Minh Nhat Trinh
    David Palecek
    Germán Mato
    Teresa Correia

Created:
    Feb 2, 2023
"""

# %%
from .processors.OPTProcessor import OPTProcessor, CPU_THREADS
from .processors.twist_batch import WORKERS as TWIST_WORKERS
from .processors.functions_utils import *
from .widget_settings import Settings, Combo_box
from ._ui_helpers import (
    BarThread,
    WIDGET_STYLE,
    choose_layer,
    make_button,
    make_card,
    make_form,
    make_header,
    make_scroll_page,
    status_label,
    tab_bar_style,
    theme_text_color,
)
import gc
import torch
import datetime
import dask.array as da
import napari
from qtpy.QtWidgets import (
    QWidget,
    QComboBox,
    QVBoxLayout,
    QTabWidget,
    QProgressBar,
    QRadioButton,
    QButtonGroup,
    QCheckBox,
)
import numpy as np
from napari.qt.threading import thread_worker
from time import time
from enum import Enum

device = "cuda" if torch.cuda.is_available() else "cpu"

# Memory used to read a lazy (dask) sinogram ahead of the reconstruction batches.
READ_BLOCK_BYTES = 256 * 1024**2


def sinogram_batches(sinos, start, stop, batch_size):
    """Yield (slice index, batch) of a (theta, Q, Z) or (Q, theta, Z) sinogram.

    A dask array is read in blocks of several batches: computing one batch at a
    time reads every projection file again for each batch.
    """
    block_size = batch_size
    if isinstance(sinos, da.Array):
        slice_bytes = sinos.shape[0] * sinos.shape[1] * sinos.dtype.itemsize
        block_size = batch_size * max(1, int(READ_BLOCK_BYTES // (slice_bytes * batch_size)))

    for block_start in range(start, stop, block_size):
        block = sinos[:, :, block_start : min(block_start + block_size, stop)]
        if isinstance(block, da.Array):
            block = block.compute()
        for offset in range(0, block.shape[2], batch_size):
            batch = block[:, :, offset : offset + batch_size]
            first = block_start + offset
            yield slice(first, first + batch.shape[2]), batch


def to_uint16(volume, low, high, chunk=64):
    """Scale a (Z, Y, X) float volume from [low, high] to [0, 65535], a few slices at a time.

    The result is the same as ``((volume - low) / (high - low) * 65535).astype(uint16)``
    but without the temporary copies of the whole volume.
    """
    output = np.empty(volume.shape, dtype=np.uint16)
    for first in range(0, volume.shape[0], chunk):
        output[first : first + chunk] = (volume[first : first + chunk] - low) / (high - low) * 65535
    return output


class Rec_modes(Enum):
    """Available reconstruction algorithms.

    Options:
        FBP_CPU: CPU filtered backprojection
        FBP_GPU: GPU filtered backprojection
        TWIST_CPU: TwIST iterative reconstruction on CPU
        TOMODL_CPU: Model-based deep learning reconstruction (CPU)
        TOMODL_GPU: Model-based deep learning reconstruction (GPU)
        TOMODL fast mode uses the optimized UNet-backed implementation.
    """

    FBP_GPU = 0
    FBP_CPU = 1
    TOMODL_GPU = 2
    TOMODL_CPU = 3
    TWIST_CPU = 6


# OPTProcessor values retained for the former UNET modes. They are now
# selected through the TOMODL "FAST mode" checkbox instead of separate methods.
TOMODL_FAST_GPU_PROCESS = 4
TOMODL_FAST_CPU_PROCESS = 5


class Compression_modes(Enum):
    """Detector-size compression settings for memory/performance trade-offs.

    Values represent target detector width used during resizing.
        HIGH → 128 pixels
        MEDIUM → 256 pixels
        LOW → 512 pixels
        NO → 1024 pixels (no compression / full resolution)
    """

    HIGH = 128
    MEDIUM = 256
    LOW = 512
    NO = 1024


class Smoothing_modes(Enum):
    """Smoothing level for CNN or iterative reconstruction filters.

    Values indicate number of smoothing iterations or diffusion strength.
    """

    LOW = 2
    MEDIUM = 4
    HIGH = 6


class Filter_modes(Enum):
    """Available filters for filtered backprojection (FBP).

    Options:
        RAMP (Ram-Lak)
        SHEPPLOGAN
        COSINE
        HAMMING
        HANN
        NO → use no filter
    """

    RAMP = "ramp"
    SHEPPLOGAN = "shepp-logan"
    COSINE = "cosine"
    HAMMING = "hamming"
    HANN = "hann"  # TODO: add hann
    NO = "NO"


class Order_Modes(Enum):
    """Sinogram axis ordering.

    Vertical   → (theta, detector, z)
    Horizontal → (detector, theta, z)
    """

    Vertical = 0
    Horizontal = 1


class ReconstructionWidget(QTabWidget):
    """Napari widget providing a full tomographic reconstruction interface.

    Supports:
        • Basic and advanced reconstruction workflows
        • Selection of image layers
        • Resizing, axis alignment, flat-field correction
        • Multiple reconstruction algorithms (FBP, TwIST, MoDL, UNet)
        • Slice-wise or full-volume reconstruction
        • Progress reporting via QThread
        • Automatic updating of Napari layers

    Args:
        viewer (napari.Viewer): Active Napari viewer instance.
    """

    name = "Reconstructor"

    def __init__(self, viewer: napari.Viewer):
        self.viewer = viewer
        super().__init__()
        self.setup_ui_basic()
        self.setup_ui_advanced()

        self.bar_thread_basic = BarThread(self)
        self.bar_thread_basic.progressChanged.connect(self.progressBar_basic.setValue)
        self.bar_thread_advanced = BarThread(self)
        self.bar_thread_advanced.progressChanged.connect(self.progressBar_advanced.setValue)
        self.set_tab_style()

    def setup_ui_basic(self):
        """Basic mode: input layer, a few settings and the reconstruction."""
        scroll, layout = make_scroll_page()
        self.addTab(scroll, "Basic Mode")
        make_header("Tomopari", "Fast reconstruction of optical and X-ray tomography", layout)

        self.choose_layer_widget_basic, self.input_status_basic = self._build_input_card(
            layout, self.select_layer_basic
        )
        self.createSettingsBasic(layout)
        layout.addStretch(1)

    def setup_ui_advanced(self):
        """Advanced mode: alignment, flat field, sizes, slices and output."""
        scroll, layout = make_scroll_page()
        self.addTab(scroll, "Advanced Mode")
        make_header("Tomopari", "Full control of the reconstruction", layout)

        self.choose_layer_widget_advanced, self.input_status_advanced = self._build_input_card(
            layout, self.select_layer_advanced
        )
        self.createSettingsAdvanced(layout)
        layout.addStretch(1)

    def _build_input_card(self, layout, on_select):
        """The "1 Input" card; returns the layer picker and the status label."""
        card = make_card("1  Input sinogram", layout)
        picker = choose_layer()
        picker.call_button.visible = False
        picker.labels = False
        native = picker.native
        for container in [native, *native.findChildren(QWidget, "magicgui.QWidget")]:
            container.setObjectName("magicrow")  # transparent, see the style
            if container.layout() is not None:
                container.layout().setContentsMargins(0, 0, 0, 0)
        for combo in native.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
        self.add_magic_function(picker, card)
        make_button(card, "Select image layer", on_select)
        status = status_label(card, "No image layer selected")
        return picker, status

    def createSettingsBasic(self, layout):
        """Create the basic-mode controls and the reconstruction button."""
        card = make_card("2  Settings", layout)
        form = make_form(card)

        self.reconbox_basic = Combo_box(
            name="Method",
            initial=Rec_modes.FBP_GPU.value,
            choices=Rec_modes,
            layout=form,
            write_function=self.set_opt_processor_basic,
        )
        self.fast_mode_basic = QCheckBox("FAST mode")
        self.fast_mode_basic.setToolTip("Use the U-Net version of ToMoDL")
        self.fast_mode_basic.setVisible(False)
        self.fast_mode_basic.toggled.connect(self.set_opt_processor_basic)
        form.addRow(self.fast_mode_basic)

        self.compression_basic = Combo_box(
            name="Compression",
            initial=Compression_modes.LOW.value,
            choices=Compression_modes,
            layout=form,
            write_function=self.set_opt_processor_basic,
        )
        self.compression_basic.combo.setToolTip(
            "Detector width of the reconstruction: HIGH 128 px, MEDIUM 256 px, LOW 512 px, NO full size"
        )
        self.smoothingbox_basic = Combo_box(
            name="Smoothing",
            initial=Smoothing_modes.MEDIUM.value,
            choices=Smoothing_modes,
            layout=form,
            write_function=self.set_opt_processor_basic,
        )
        self.smoothingbox_basic.combo.setToolTip("ToMoDL iterations: LOW 2, MEDIUM 4, HIGH 6")

        self.orderbox_basic = Combo_box(
            name="Rotation axis",
            initial=Order_Modes.Vertical.value,
            choices=Order_Modes,
            layout=form,
            write_function=self.set_opt_processor_basic,
        )
        self.is_half_rotation_basic = Settings(
            "Half rotation (0-180\u00b0)",
            dtype=bool,
            initial=False,
            layout=form,
            write_function=self.set_opt_processor_basic,
        )
        self.registerbox_basic = Settings(
            "Automatic axis alignment",
            dtype=bool,
            initial=False,
            layout=form,
            write_function=self.set_opt_processor_basic,
        )

        self.settings_cards_basic = [card.parentWidget()]
        self.reconstruct_button_basic = make_button(
            layout, "Reconstruct", self.stack_reconstruction_basic, primary=True
        )
        self.progressBar_basic = self._build_progress_bar(layout)
        self.run_status_basic = status_label(layout)

        self.reconbox_basic.combo.currentIndexChanged.connect(self.update_basic_fast_mode_visibility)
        self.reconbox_basic.combo.currentIndexChanged.connect(self.update_enabled_basic)
        self.update_enabled_basic()

    def createSettingsAdvanced(self, layout):
        """Create the advanced-mode controls and the reconstruction button."""
        write = self.set_opt_processor_advanced

        # --- method ------------------------------------------------------
        method_card = make_card("2  Method", layout)
        form = make_form(method_card)
        self.reconbox_advanced = Combo_box(
            name="Method",
            initial=Rec_modes.FBP_GPU.value,
            choices=Rec_modes,
            layout=form,
            write_function=write,
        )
        self.fast_mode_advanced = QCheckBox("FAST mode")
        self.fast_mode_advanced.setToolTip("Use the U-Net version of ToMoDL")
        self.fast_mode_advanced.setVisible(False)
        self.fast_mode_advanced.toggled.connect(write)
        form.addRow(self.fast_mode_advanced)
        self.iterations_advanced = Settings("Smoothing level", dtype=int, initial=2, layout=form, write_function=write)
        self.iterations_advanced.sbox.setToolTip("Number of ToMoDL iterations")
        self.filterbox_advanced = Combo_box(
            name="FBP filter",
            initial=Filter_modes.RAMP.value,
            choices=Filter_modes,
            layout=form,
            write_function=write,
        )
        self.reshapebox_advanced = Settings(
            "Resize volume", dtype=bool, initial=True, layout=form, write_function=write
        )
        self.resizebox_advanced = Settings(
            "Reconstruction size", dtype=int, initial=128, layout=form, write_function=write
        )
        self.clipcirclebox_advanced = Settings(
            "Clip to circle", dtype=bool, initial=True, layout=form, write_function=write
        )

        # --- geometry and preprocessing ----------------------------------
        geometry_card = make_card("3  Geometry", layout)
        form = make_form(geometry_card)
        self.orderbox_advanced = Combo_box(
            name="Rotation axis",
            initial=Order_Modes.Vertical.value,
            choices=Order_Modes,
            layout=form,
            write_function=write,
        )
        self.is_half_rotation_advanced = Settings(
            "Half rotation (0-180\u00b0)", dtype=bool, initial=False, layout=form, write_function=write
        )
        self.registerbox_advanced = Settings(
            "Automatic axis alignment", dtype=bool, initial=False, layout=form, write_function=write
        )
        self.manualalignbox_advanced = Settings(
            "Manual axis alignment", dtype=bool, initial=False, layout=form, write_function=write
        )
        self.alignbox_advanced = Settings(
            "Axis shift (px)",
            dtype=float,
            vmin=-500,
            vmax=500,
            initial=0,
            layout=form,
            write_function=write,
        )
        self.flat_correction_advanced = Settings(
            "Flat-field correction", dtype=bool, initial=False, layout=form, write_function=write
        )
        self.keep_object_advanced = Settings(
            "Keep object when shifting", dtype=bool, initial=False, layout=form, write_function=write
        )
        self.keep_object_advanced.sbox.setToolTip(
            "Widen the detector by the shift instead of cutting off one side (needs Resize volume)"
        )
        self.absorbance_advanced = Settings(
            "Absorbance (-log)", dtype=bool, initial=False, layout=form, write_function=write
        )
        self.absorbance_advanced.sbox.setToolTip(
            "Bright-field data: reconstruct -log(intensity / flat field). Leave off for fluorescence"
        )

        # --- slices and output -------------------------------------------
        output_card = make_card("4  Slices and output", layout)
        radio_layout = QVBoxLayout()  # stacked, to fit a narrow dock
        self.fullvolume_advanced_mode = QRadioButton("Full volume")
        self.one_slice_advanced_mode = QRadioButton("One slice")
        self.multiple_slices_advanced = QRadioButton("Slices")
        self.multiple_slices_advanced.setToolTip("Slices 0 to the slice number")
        self.fullvolume_advanced_mode.setChecked(True)
        self.radio_group_advanced = QButtonGroup()
        self.radio_group_advanced.addButton(self.fullvolume_advanced_mode, 0)  # id 0 -> Full volume
        self.radio_group_advanced.addButton(self.one_slice_advanced_mode, 1)  # id 1 -> One slice
        self.radio_group_advanced.addButton(self.multiple_slices_advanced, 2)  # id 2 -> Multiple slices
        self.radio_group_advanced.setExclusive(True)
        self.radio_group_advanced.idClicked.connect(write)
        for button in self.radio_group_advanced.buttons():
            radio_layout.addWidget(button)
        output_card.addLayout(radio_layout)

        form = make_form(output_card)
        self.slices_advanced = Settings("Slice #", dtype=int, initial=0, layout=form, write_function=write)
        self.batch_size_advanced = Settings("Batch size", dtype=int, initial=32, layout=form, write_function=write)
        self.batch_size_advanced.sbox.setToolTip("Slices per GPU batch; lower it if the GPU runs out of memory")
        self.invert_color_advanced = Settings(
            "Invert colors", dtype=bool, initial=False, layout=form, write_function=write
        )
        self.output_conversion_advanced = Settings(
            "16-bit conversion", dtype=bool, initial=True, layout=form, write_function=write
        )

        self.settings_cards_advanced = [c.parentWidget() for c in (method_card, geometry_card, output_card)]
        self.reconstruct_button_advanced = make_button(
            layout, "Reconstruct", self.stack_reconstruction_advanced, primary=True
        )
        self.progressBar_advanced = self._build_progress_bar(layout)
        self.run_status_advanced = status_label(layout)

        # grey out the controls that have no effect with the current choices
        self.reconbox_advanced.combo.currentIndexChanged.connect(self.update_fast_mode_visibility)
        for signal in (
            self.reconbox_advanced.combo.currentIndexChanged,
            self.reshapebox_advanced.sbox.toggled,
            self.registerbox_advanced.sbox.toggled,
            self.manualalignbox_advanced.sbox.toggled,
            self.flat_correction_advanced.sbox.toggled,
            self.radio_group_advanced.buttonToggled,
        ):
            signal.connect(self.update_enabled_advanced)
        self.update_enabled_advanced()

    def _build_progress_bar(self, layout):
        bar = QProgressBar()
        bar.setTextVisible(False)
        layout.addWidget(bar)
        return bar

    def update_enabled_basic(self, *args):
        """Smoothing only applies to ToMoDL."""
        self.smoothingbox_basic.set_enabled(
            self.reconbox_basic.current_data in {Rec_modes.TOMODL_GPU.value, Rec_modes.TOMODL_CPU.value}
        )

    def update_enabled_advanced(self, *args):
        """Grey out the settings that the current choices do not use."""
        method = self.reconbox_advanced.current_data
        self.iterations_advanced.set_enabled(method in {Rec_modes.TOMODL_GPU.value, Rec_modes.TOMODL_CPU.value})
        self.filterbox_advanced.set_enabled(method in {Rec_modes.FBP_GPU.value, Rec_modes.FBP_CPU.value})
        self.batch_size_advanced.set_enabled(method in {Rec_modes.FBP_GPU.value, Rec_modes.TOMODL_GPU.value})
        self.resizebox_advanced.set_enabled(self.reshapebox_advanced.val)
        self.alignbox_advanced.set_enabled(
            self.manualalignbox_advanced.val and not self.registerbox_advanced.val
        )
        self.slices_advanced.set_enabled(not self.fullvolume_advanced_mode.isChecked())
        self.keep_object_advanced.set_enabled(
            self.reshapebox_advanced.val and (self.registerbox_advanced.val or self.manualalignbox_advanced.val)
        )
        self.absorbance_advanced.set_enabled(not self.flat_correction_advanced.val)  # it takes the logarithm too

    def show_image(self, image_values, fullname, min_value=0, max_value=65535, **kwargs):

        if "scale" in kwargs.keys():
            scale = kwargs["scale"]
        else:
            scale = [1.0] * image_values.ndim

        if "hold" in kwargs.keys() and fullname in self.viewer.layers:

            self.viewer.layers[fullname].data = image_values
            self.viewer.layers[fullname].scale = scale

        else:
            layer = self.viewer.add_image(
                image_values,
                name=fullname,
                scale=scale,
                cache=False,
                multiscale=False,
                contrast_limits=[min_value, max_value],
            )
            return layer

    def select_layer_basic(self, *args):
        """Use the layer chosen in the basic tab as the input sinogram."""
        self._select_layer(
            self.choose_layer_widget_basic, self.input_status_basic, "h_basic", self.start_opt_processor_basic
        )

    def select_layer_advanced(self, *args):
        """Use the layer chosen in the advanced tab as the input sinogram."""
        self._select_layer(
            self.choose_layer_widget_advanced,
            self.input_status_advanced,
            "h_advanced",
            self.start_opt_processor_advanced,
        )

    def _select_layer(self, picker, status, processor_name, start_processor):
        """Store the input type and name, estimate the flat field, start the processor.

        Args:
            picker: magicgui layer picker of the tab.
            status (QLabel): where the selection is shown.
            processor_name (str): "h_basic" or "h_advanced".
            start_processor (callable): creates that processor.
        """
        sinos = picker.image.value
        if sinos is None:
            status.setText("No image layer to select")
            return

        if sinos.data.ndim == 3 and sinos.data.shape[2] > 1:
            self.flat_field_advanced = flat_field_estimate(sinos.data[0])
            print(f"Flat-field estimate: {self.flat_field_advanced}")
            self.input_type = "3D"
        elif sinos.data.ndim == 2:
            self.input_type = "2D"
        else:
            status.setText(f"Unsupported shape {sinos.data.shape}: select a 2D or 3D image")
            return

        self.imageRaw_name = sinos.name
        if not hasattr(self, processor_name):
            start_processor()
        print(f"Selected image layer: {sinos.name} {sinos.data.shape}")
        shape = " \u00d7 ".join(str(n) for n in sinos.data.shape)
        status.setText(f"\u2713 {sinos.name}  \u00b7  {shape}  \u00b7  {self.input_type}")

    def _has_input(self, processor_name, run_status):
        """Tell the user when there is no usable input layer."""
        if hasattr(self, processor_name) and self.imageRaw_name in self.viewer.layers:
            return True
        run_status.setText("Select an image layer first")
        return False

    def _start_worker(self, worker, on_result, mode):
        """Run a reconstruction worker and keep the panel in step with it.

        Args:
            worker: napari thread worker.
            on_result (callable): receives the reconstructed stack.
            mode (str): "basic" or "advanced".
        """
        button = getattr(self, f"reconstruct_button_{mode}")
        status = getattr(self, f"run_status_{mode}")
        input_card = getattr(self, f"choose_layer_widget_{mode}").native.parentWidget()
        cards = [input_card, *getattr(self, f"settings_cards_{mode}")]
        started = time()

        def set_running(running):
            button.setEnabled(not running)
            button.setText("Reconstructing\u2026" if running else "Reconstruct")
            for card in cards:  # settings must not change during a run
                card.setEnabled(not running)

        def show_result(stack):
            on_result(stack)
            status.setText(f"\u2713 Done in {time() - started:.1f} s  \u00b7  layer {mode}_{self.imageRaw_name}")

        worker.returned.connect(show_result)
        worker.errored.connect(lambda error: status.setText(f"\u2717 {type(error).__name__}: {error}"))
        worker.finished.connect(lambda: set_running(False))
        worker.finished.connect(lambda: self._release_processor(mode))
        set_running(True)
        status.setText("Running\u2026")
        worker.start()

    def _release_processor(self, mode):
        """Free the GPU memory the processor kept for the batches of the run."""
        processor = getattr(self, f"h_{mode}", None)
        if processor is not None:
            processor.release()
            torch.cuda.empty_cache()

    def stack_reconstruction_basic(self):
        """Run full-volume or single-slice reconstruction in Basic Mode.

        Performs:
            • Preprocessing of sinogram (axis swap, resizing)
            • Optional axis alignment
            • Reconstruction using selected algorithm
            • GPU batching when available
            • Scaling and conversion to uint16
            • Automatic display in Napari

        Runs in a background thread to keep UI responsive.
        """
        if not self._has_input("h_basic", self.run_status_basic):
            return
        # settings chosen before the layer was selected must apply too
        self.set_opt_processor_basic()
        self.scale_image_basic = self.viewer.layers[self.imageRaw_name].scale
        self._found_shift = None

        def update_opt_image_basic(stack):
            # stack = next((arg for arg in reversed(args) if isinstance(arg, np.ndarray)), args[-1])

            imname = "basic_" + self.imageRaw_name
            self.show_image(
                stack,
                fullname=imname,
                min_value=0,
                max_value=65535,
                scale=self.scale_image_basic,
            )
            if self._found_shift is not None:
                self.alignbox_advanced.val = self._found_shift
            print("Stack reconstruction completed")
            gc.collect()
            torch.cuda.empty_cache()

        @thread_worker
        def _reconstruct_basic():
            """
            ToDO: Link projections
            """

            sinos = self._oriented_sinograms(self.h_basic, self.orderbox_basic.val)

            original_size = self.h_basic.Q

            if self.compression_basic.text in {"HIGH", "MEDIUM", "LOW"}:
                size_compression = Compression_modes[self.compression_basic.text].value
            else:
                size_compression = original_size
            optVolume = np.empty((self.h_basic.Z, size_compression, size_compression), dtype=np.float32)
            # -------------------------------------------------------------------------
            # Automatic centre-shift correction
            # -------------------------------------------------------------------------
            if self.registerbox_basic.val:
                sinos, shift_value = find_center_shift(
                    sinos,
                    resize_shape=size_compression,
                    bar_thread=self.bar_thread_basic,
                    half_rotation=self.is_half_rotation_basic.val,
                    order_mode=self.orderbox_basic.val,
                    device=device,
                )
                self._found_shift = shift_value

            # -------------------------------------------------------------------------
            # Determine the slices to reconstruct
            # -------------------------------------------------------------------------
            if self.input_type == "3D":
                slice_start = 0
                slice_stop = self.h_basic.Z
            else:
                # A 2D input is stored as one slice.
                slice_start = 0
                slice_stop = 1

            # -------------------------------------------------------------------------
            # Determine batch size
            # -------------------------------------------------------------------------
            gpu_modes = {
                Rec_modes.FBP_GPU.value,
                Rec_modes.TOMODL_GPU.value,
            }

            if self.reconbox_basic.current_data == Rec_modes.TWIST_CPU.value:
                batch_size = TWIST_WORKERS  # one process per slice
            elif self.reconbox_basic.val in gpu_modes:
                if size_compression <= 128:
                    batch_size = 32
                elif size_compression <= 256:
                    batch_size = 16
                elif size_compression <= 512:
                    batch_size = 8
                elif size_compression > 1024 and self.reconbox_basic.val == Rec_modes.TOMODL_GPU.value:
                    batch_size = 1  # the network's activations of 4 such slices need more than 12 GB
                else:
                    batch_size = 4
            elif self.reconbox_basic.val == Rec_modes.FBP_CPU.value:
                batch_size = CPU_THREADS  # one thread per slice
            else:
                batch_size = 1

            # Avoid using a batch larger than the number of available slices.
            batch_size = min(
                batch_size,
                max(1, slice_stop - slice_start),
            )

            # -------------------------------------------------------------------------
            # Reconstruction
            # -------------------------------------------------------------------------
            self.bar_thread_basic.start()
            self.bar_thread_basic.max = slice_stop
            time_in = datetime.datetime.now()
            self.global_min, self.global_max = np.inf, -np.inf
            for zidx, source in sinogram_batches(sinos, slice_start, slice_stop, batch_size):
                print(f"Reconstructing slices {zidx.start} to {zidx.stop - 1}", end="\r")

                # Input sinogram layout:
                #     (theta, detector_pixels, Z)
                source = source.astype(
                    np.float32,
                    copy=False,
                )

                # ---------------------------------------------------------------------
                # Resize only the current batch when necessary.
                #
                # Remove this block if the basic-mode sinograms have already been
                # resized before entering this reconstruction section.
                #
                # Expected resize_batch input/output:
                #     (theta, detector_pixels, batch)
                # ---------------------------------------------------------------------
                if source.shape[1] != size_compression:
                    source = self.h_basic.resize_batch(source)

                # Reconstruction expects:
                #     (detector_pixels, theta, batch)
                source_t = source.transpose((1, 0, 2)) if self.orderbox_basic.val == 0 else source
                if self.registerbox_basic.val:
                    source_t = shift_volume_one_axis_cv2(
                        source_t,
                        shift_value,
                        axis=0,
                    )
                # Ensure that the reconstruction backend receives a contiguous
                # float32 array. This is especially useful for GPU reconstruction.
                stack = np.ascontiguousarray(
                    source_t,
                    dtype=np.float32,
                )

                reconstructed_batch = self.h_basic.reconstruct(stack)
                self.global_min = min(self.global_min, reconstructed_batch.min())
                self.global_max = max(self.global_max, reconstructed_batch.max())
                optVolume[zidx] = np.moveaxis(reconstructed_batch, -1, 0)

                # Update progress using the actual end of the current batch.
                self.bar_thread_basic.value = zidx.stop
                self.bar_thread_basic.run()

            total_time = datetime.datetime.now() - time_in

            print("\nComputation time total: {:.3f} s".format(total_time.total_seconds()))

            # -------------------------------------------------------------------------
            # Update image scale after compression
            # -------------------------------------------------------------------------
            if self.compression_basic.text in {"HIGH", "MEDIUM", "LOW"}:
                resize_ratio = original_size / size_compression

                if self.input_type == "3D":
                    self.scale_image_basic = [
                        self.scale_image_basic[0],
                        self.scale_image_basic[1] * resize_ratio,
                        self.scale_image_basic[2] * resize_ratio,
                    ]
                else:
                    self.scale_image_basic = [
                        self.scale_image_basic[0] * resize_ratio,
                        self.scale_image_basic[1],
                    ]

            # -------------------------------------------------------------------------
            # Stop progress thread
            # -------------------------------------------------------------------------
            self.bar_thread_basic.value = 0
            self.bar_thread_basic.run()
            self.bar_thread_basic.quit()

            # -------------------------------------------------------------------------
            # Convert reconstructed data to uint16
            # -------------------------------------------------------------------------
            print("min and max values of the reconstruction:", self.global_min, self.global_max)
            optVolume = to_uint16(optVolume, self.global_min, self.global_max)
            self.global_min, self.global_max = 0, 65535
            print("reconstruction shape:", optVolume.shape)
            # convert to dask array

            # -------------------------------------------------------------------------
            # Return result
            # -------------------------------------------------------------------------
            if self.input_type == "3D":
                return optVolume

            return optVolume[0]

        self._reconstruction_worker_basic = _reconstruct_basic()
        self._start_worker(self._reconstruction_worker_basic, update_opt_image_basic, "basic")

    def stack_reconstruction_advanced(self):
        """Run reconstruction using Advanced Mode settings.

        Supports:
            • Flat-field correction
            • Manual or automatic rotational alignment
            • Custom reconstruction size
            • Full, single, or multiple-slice reconstruction
            • GPU batch processing
            • Optional output conversion to 16-bit

        Output volume is automatically pushed to Napari.
        """
        if not self._has_input("h_advanced", self.run_status_advanced):
            return
        self.set_opt_processor_advanced()
        self.scale_image_advanced = self.viewer.layers[self.imageRaw_name].scale
        self._found_shift = None

        def update_opt_image_advanced(stack):
            # stack = next((arg for arg in reversed(args) if isinstance(arg, np.ndarray)), args[-1])

            imname = "advanced_" + self.imageRaw_name
            self.show_image(
                stack,
                fullname=imname,
                min_value=self.global_min,
                max_value=self.global_max,
                scale=self.scale_image_advanced,
            )
            if self._found_shift is not None:
                self.alignbox_advanced.val = self._found_shift
            print("Stack reconstruction completed")
            gc.collect()
            torch.cuda.empty_cache()

        @thread_worker
        def _reconstruct_advanced():
            """
            ToDO: Link projections
            """

            sinos = self._oriented_sinograms(self.h_advanced, self.orderbox_advanced.val)

            original_size = self.h_advanced.Q

            # -------------------------------------------------------------------------
            # Resize only if required
            # Warning: this operation may still create a large full-volume allocation.
            # -------------------------------------------------------------------------
            if self.reshapebox_advanced.val:
                reconstruction_size = self.resizebox_advanced.val
            else:
                reconstruction_size = original_size

            detector_size = None
            if self.reshapebox_advanced.val:
                # the detector size resize_batch will produce
                detector_size = self.resizebox_advanced.val
                if not self.clipcirclebox_advanced.val:
                    detector_size = int(np.ceil(detector_size * np.sqrt(2.0)))

            if self.registerbox_advanced.val:
                sinos, shift_value = find_center_shift(
                    sinos,
                    resize_shape=detector_size,
                    bar_thread=self.bar_thread_advanced,
                    half_rotation=self.is_half_rotation_advanced.val,
                    order_mode=self.orderbox_advanced.val,
                    device=device,
                )
                self._found_shift = shift_value

            elif self.manualalignbox_advanced.val:
                shift_value = self.alignbox_advanced.val

            # With "Keep object when shifting" the detector is widened before it is resized,
            # so the shift is converted to pixels of the original detector.
            keep_object = (
                self.keep_object_advanced.val
                and self.reshapebox_advanced.val
                and (self.registerbox_advanced.val or self.manualalignbox_advanced.val)
            )
            detector_axis = 1 if self.orderbox_advanced.val == 0 else 0
            field_size = original_size
            if keep_object:
                shift_original = shift_value * original_size / detector_size
                field_size = original_size + 2 * int(np.ceil(abs(shift_original)))

            # -----------------------------------------------------------------------
            # Determine the slices to reconstruct
            # -------------------------------------------------------------------------
            if self.input_type == "3D" and self.one_slice_advanced_mode.isChecked():
                slice_start = int(self.slices_advanced.val)
                slice_stop = slice_start + 1

            elif self.input_type == "3D" and self.multiple_slices_advanced.isChecked():
                slice_start = 0
                slice_stop = min(
                    self.slices_advanced.val + 1,
                    self.h_advanced.Z,
                )

            else:
                slice_start = 0
                slice_stop = self.h_advanced.Z

            if slice_start >= self.h_advanced.Z:
                raise ValueError(f"Slice # {slice_start} is outside the stack of {self.h_advanced.Z} slices")
            # only the slices that are reconstructed take memory
            optVolume = np.empty((slice_stop - slice_start, reconstruction_size, reconstruction_size), dtype=np.float32)

            # -------------------------------------------------------------------------
            # Determine batch size
            # -------------------------------------------------------------------------
            gpu_modes = {
                Rec_modes.FBP_GPU.value,
                Rec_modes.TOMODL_GPU.value,
            }

            if self.reconbox_advanced.current_data == Rec_modes.TWIST_CPU.value:
                batch_size = TWIST_WORKERS  # one process per slice
            elif self.reconbox_advanced.val in gpu_modes:
                batch_size = max(1, int(self.batch_size_advanced.val))
                if self.reconbox_advanced.val == Rec_modes.TOMODL_GPU.value:
                    # the activations of the network need about 1.5 kB per pixel and slice
                    limit = 8 if reconstruction_size <= 512 else 4 if reconstruction_size <= 1024 else 1
                    batch_size = min(batch_size, limit)
            elif self.reconbox_advanced.val == Rec_modes.FBP_CPU.value:
                batch_size = CPU_THREADS  # one thread per slice
            else:
                batch_size = 1

            batch_size = min(batch_size, slice_stop - slice_start)
            if self.flat_correction_advanced.val:
                print("Using flat-field correction")
                flat_field = self.flat_field_advanced
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            # -------------------------------------------------------------------------
            # Reconstruction
            # -------------------------------------------------------------------------
            self.bar_thread_advanced.start()
            self.bar_thread_advanced.max = slice_stop

            time_in = time()
            self.global_min, self.global_max = np.inf, -np.inf
            for zidx, source in sinogram_batches(sinos, slice_start, slice_stop, batch_size):
                print(f"Reconstructing slices {zidx.start} to {zidx.stop - 1}", end="\r")

                # -------------------------------------------------------------
                # 2. Convert/correct the batch before resizing
                # -------------------------------------------------------------

                if self.flat_correction_advanced.val:
                    source = np.array(source)  # a copy: the input layer stays untouched
                    for image in range(source.shape[2]):
                        image_clahe = np.copy(source[:, :, image])
                        image_clahe = -np.log(image_clahe / flat_field)

                        image_clahe = (image_clahe - np.min(image_clahe)) / (np.max(image_clahe) - np.min(image_clahe))
                        image_clahe = clahe.apply((image_clahe * 65535).astype(np.uint16, copy=False))
                        source[:, :, image] = image_clahe.astype(np.float32, copy=False)

                source = source.astype(np.float32, copy=False)

                if self.absorbance_advanced.val and not self.flat_correction_advanced.val:
                    source = to_absorbance(source, getattr(self, "flat_field_advanced", np.nan))
                if keep_object:
                    source = pad_and_shift_detector(source, shift_original, detector_axis)

                # -------------------------------------------------------------
                # 3. Resize only the current batch
                #
                # Input:
                #     (theta, Q, batch)
                #
                # Output:
                #     (theta, resized_Q, batch)
                # -------------------------------------------------------------
                if self.reshapebox_advanced.val:
                    source = self.h_advanced.resize_batch(source)

                # -------------------------------------------------------------
                # 4. Reorder for the reconstruction function
                #
                # (theta, Q, batch) -> (Q, theta, batch)
                # -------------------------------------------------------------
                source_t = source.transpose((1, 0, 2)) if self.orderbox_advanced.val == 0 else source

                if (self.manualalignbox_advanced.val or self.registerbox_advanced.val) and not keep_object:
                    source_t = shift_volume_one_axis_cv2(
                        source_t,
                        shift_value,
                        axis=0,
                    )
                # Ensure the array passed to the reconstruction function is
                # contiguous in memory.
                stack = np.ascontiguousarray(
                    source_t,
                    dtype=np.float32,
                )

                # -------------------------------------------------------------
                # 5. Reconstruct the current batch
                # -------------------------------------------------------------
                reconstructed_batch = self.h_advanced.reconstruct(stack)
                self.global_min = min(self.global_min, reconstructed_batch.min())
                self.global_max = max(self.global_max, reconstructed_batch.max())
                optVolume[zidx.start - slice_start : zidx.stop - slice_start] = np.moveaxis(reconstructed_batch, -1, 0)

                # -------------------------------------------------------------
                # 6. Update progress
                # -------------------------------------------------------------
                self.bar_thread_advanced.value = zidx.stop
                self.bar_thread_advanced.run()

            print("Computation time total: {} s".format(round(time() - time_in, 3)))

            self.bar_thread_advanced.value = 0
            self.bar_thread_advanced.run()

            if self.reshapebox_advanced.val:
                if (
                    self.fullvolume_advanced_mode.isChecked() or self.multiple_slices_advanced.isChecked()
                ) and self.input_type == "3D":
                    # self.scale_image_advanced = [
                    #     self.scale_image_advanced[0] / original_size * self.resizebox_advanced.val,
                    #     self.scale_image_advanced[1],
                    #     self.scale_image_advanced[2],
                    # ]
                    self.scale_image_advanced = [
                        self.scale_image_advanced[0],
                        self.scale_image_advanced[1] * field_size / self.resizebox_advanced.val,
                        self.scale_image_advanced[2] * field_size / self.resizebox_advanced.val,
                    ]
                else:
                    self.scale_image_advanced = [
                        self.scale_image_advanced[0] * field_size / self.resizebox_advanced.val,
                        self.scale_image_advanced[1] * field_size / self.resizebox_advanced.val,
                    ]
            else:
                if self.one_slice_advanced_mode.isChecked() and self.input_type == "3D":
                    self.scale_image_advanced = [1.0, 1.0]

            self.bar_thread_advanced.value = 0
            self.bar_thread_advanced.run()
            self.bar_thread_advanced.quit()

            # convert to uint16
            if self.output_conversion_advanced.val == True:
                print("min: ", self.global_min, "max: ", self.global_max)
                optVolume = to_uint16(optVolume, self.global_min, self.global_max)
                self.global_min, self.global_max = 0, 65535
                print("done converting to uint16")
            if self.invert_color_advanced.val:
                optVolume = self.global_max - optVolume

            if self.one_slice_advanced_mode.isChecked() and self.input_type == "3D":
                # print("scale image advanced: ", self.scale_image_advanced)
                return optVolume[0]
            elif self.fullvolume_advanced_mode.isChecked() and self.input_type == "3D":
                return optVolume
            elif self.multiple_slices_advanced.isChecked() and self.input_type == "3D":
                number_of_slices = min(
                    int(self.slices_advanced.val) + 1,
                    int(optVolume.shape[0]),
                )
                return optVolume[:number_of_slices]
            else:
                return optVolume[0]

        self._reconstruction_worker_advanced = _reconstruct_advanced()
        self._start_worker(self._reconstruction_worker_advanced, update_opt_image_advanced, "advanced")

    def _oriented_sinograms(self, processor, order_mode):
        """Return the input with slices last and record its sizes on `processor`.

        Vertical order gives (theta, Q, Z), horizontal order (Q, theta, Z).
        A 2D input becomes a volume with one slice.
        """
        raw_sinos = self.get_sinos()
        if self.input_type == "3D":
            # moveaxis keeps a view, not a copy
            sinos = np.moveaxis(raw_sinos, 1, 2) if order_mode == 0 else np.moveaxis(raw_sinos, 0, 1)
        else:
            sinos = raw_sinos.T[..., None]

        if order_mode == 0:
            processor.theta, processor.Q, processor.Z = sinos.shape
        else:
            processor.Q, processor.theta, processor.Z = sinos.shape
        return sinos

    def get_sinos(self):
        """Return the currently selected sinogram layer.

        Returns:
            ndarray: Sinogram data.
        Raises:
            KeyError: If no valid sinogram layer is selected.
        """
        try:
            return self.viewer.layers[self.imageRaw_name].data
        except:
            raise (KeyError(r"Please select a valid 3D image ($\theta$, q, z)"))

    def set_opt_processor_basic(self, *args):
        """Update OPTProcessor parameters for Basic Mode.

        Applies UI-selected settings to:
            • Reconstruction method
            • Compression level
            • Rotation axis mode
            • Smoothing iterations
            • Batch size
            • Half rotation
        """

        if hasattr(self, "h_basic"):

            self.h_basic.resize_val = Compression_modes[self.compression_basic.text].value
            self.h_basic.rec_process = self.get_basic_reconstruction_mode()
            self.h_basic.order_mode = self.orderbox_basic.val
            self.h_basic.clip_to_circle = True
            self.h_basic.use_filter = True
            self.h_basic.filter_FBP = Filter_modes.RAMP.value
            size_compression = Compression_modes[self.compression_basic.text].value
            if self.reconbox_basic.val in {
                Rec_modes.FBP_GPU.value,
                Rec_modes.TOMODL_GPU.value,
            }:
                if size_compression == 128:
                    self.h_basic.batch_size = 32
                elif size_compression == 256:
                    self.h_basic.batch_size = 16
                elif size_compression == 512:
                    self.h_basic.batch_size = 8
                else:
                    self.h_basic.batch_size = 4
            else:
                self.h_basic.batch_size = 1

            self.h_basic.invert_color = False
            self.h_basic.is_half_rotation = self.is_half_rotation_basic.val
            self.h_basic.iterations = Smoothing_modes[self.smoothingbox_basic.text].value
            self.h_basic.set_reconstruction_process()

    def update_basic_fast_mode_visibility(self, *args):
        """Show FAST mode only for basic ToMoDL reconstruction methods."""
        tomodl_modes = {
            Rec_modes.TOMODL_GPU.value,
            Rec_modes.TOMODL_CPU.value,
        }
        self.fast_mode_basic.setVisible(self.reconbox_basic.current_data in tomodl_modes)

    def get_basic_reconstruction_mode(self):
        """Resolve basic TOMODL FAST selections to their processor path."""
        mode = self.reconbox_basic.current_data
        if not self.fast_mode_basic.isChecked():
            return mode
        if mode == Rec_modes.TOMODL_GPU.value:
            return TOMODL_FAST_GPU_PROCESS
        if mode == Rec_modes.TOMODL_CPU.value:
            return TOMODL_FAST_CPU_PROCESS
        return mode

    def set_opt_processor_advanced(self, *args):
        """Update OPTProcessor parameters for Advanced Mode.

        Applies:
            • Resize settings
            • Reconstruction algorithm
            • Filter type
            • Axis mode
            • Batch size
            • Denoising iterations
            • Half rotation mode
            • Color inversion & clipping
        """

        if hasattr(self, "h_advanced"):

            self.h_advanced.resize_val = self.resizebox_advanced.val
            self.h_advanced.rec_process = self.get_advanced_reconstruction_mode()
            self.h_advanced.order_mode = self.orderbox_advanced.val
            self.h_advanced.clip_to_circle = self.clipcirclebox_advanced.val
            self.h_advanced.use_filter = True if self.filterbox_advanced.text != "NO" else False
            self.h_advanced.filter_FBP = Filter_modes[self.filterbox_advanced.text].value
            self.h_advanced.batch_size = self.batch_size_advanced.val
            self.h_advanced.invert_color = self.invert_color_advanced.val
            self.h_advanced.is_half_rotation = self.is_half_rotation_advanced.val
            self.h_advanced.iterations = self.iterations_advanced.val
            self.h_advanced.set_reconstruction_process()

    def update_fast_mode_visibility(self, *args):
        """Show FAST mode only for ToMoDL reconstruction methods."""
        tomodl_modes = {
            Rec_modes.TOMODL_GPU.value,
            Rec_modes.TOMODL_CPU.value,
        }
        self.fast_mode_advanced.setVisible(self.reconbox_advanced.current_data in tomodl_modes)

    def get_advanced_reconstruction_mode(self):
        """Resolve TOMODL FAST selections to their processor implementation."""
        mode = self.reconbox_advanced.current_data
        if not self.fast_mode_advanced.isChecked():
            return mode
        if mode == Rec_modes.TOMODL_GPU.value:
            return TOMODL_FAST_GPU_PROCESS
        if mode == Rec_modes.TOMODL_CPU.value:
            return TOMODL_FAST_CPU_PROCESS
        return mode

    def start_opt_processor_basic(self):
        """Initialize or reset the Basic Mode OPTProcessor instance."""
        self.isCalibrated = False

        if hasattr(self, "h_basic"):
            self.stop_opt_processor_basic()
            self.start_opt_processor_basic()
        else:
            print("Reset")
            self.h_basic = OPTProcessor()

    def stop_opt_processor_basic(self):
        if hasattr(self, "h_basic"):
            delattr(self, "h_basic")

    def start_opt_processor_advanced(self):
        """Initialize or reset the Advanced Mode OPTProcessor instance."""
        self.isCalibrated = False

        if hasattr(self, "h_advanced"):
            self.stop_opt_processor_advanced()
            self.start_opt_processor_advanced()
        else:
            print("Reset")
            self.h_advanced = OPTProcessor()

    def stop_opt_processor_advanced(self):
        if hasattr(self, "h_advanced"):
            delattr(self, "h_advanced")

    # def reset_processor(self, *args):

    #     self.isCalibrated = False
    #     self.stop_opt_processor()
    #     self.start_opt_processor()

    def add_magic_function(self, widget, _layout):
        """Attach a magicgui widget to the layout and auto-refresh layer list.

        Args:
            widget: MagicGUI widget instance.
            _layout: Parent Qt layout.
        """
        self.viewer.layers.events.inserted.connect(widget.reset_choices)
        self.viewer.layers.events.removed.connect(widget.reset_choices)
        _layout.addWidget(widget.native)

    def set_tab_style(self):
        self.setDocumentMode(True)
        self.tabBar().setDrawBase(False)
        self.setStyleSheet(WIDGET_STYLE)
        self._apply_theme()
        try:  # follow napari when the theme is switched
            self.viewer.events.theme.connect(self._apply_theme)
        except Exception:
            pass

    def _apply_theme(self, *args):
        """Tab text in the colour of the current napari theme."""
        self.tabBar().setStyleSheet(tab_bar_style(theme_text_color(self.viewer)))
