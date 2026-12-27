# tomopari

[![License MIT](https://img.shields.io/pypi/l/tomopari.svg?color=green)](https://github.com/obandomarcos/ToMoDL/blob/nhattm/tomopari/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/tomopari.svg?color=green)](https://pypi.org/project/tomopari)
[![Python Version](https://img.shields.io/pypi/pyversions/tomopari.svg?color=green)](https://python.org)
<!-- [![tests](https://github.com/marcoso96/tomopari/workflows/tests/badge.svg)](https://github.com/marcoso96/tomopari/actions) -->
<!-- [![codecov](https://codecov.io/gh/marcoso96/tomopari/branch/main/graph/badge.svg)](https://codecov.io/gh/marcoso96/tomopari) -->
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/tomopari)](https://napari-hub.org/plugins/tomopari)

A plugin for accelerated tomographic reconstruction.

----------------------------------

This [napari] plugin was generated with [Cookiecutter] using [@napari]'s [cookiecutter-napari-plugin] template.

<!--
Don't miss the full getting started guide to set up your new package:
https://github.com/napari/cookiecutter-napari-plugin#getting-started

and review the napari docs for plugin developers:
https://napari.org/stable/plugins/index.html
-->
## 🔬 Introduction

**tomopari** is a [napari](https://napari.org/) plugin that enables users to easily reconstruct tomography images directly from raw projection data. Simply load an ordered stack of projection files into the napari viewer, and the plugin takes care of reconstructing the corresponding tomographic volume.  

## 💻 Installation

### One click (recommended)

Download one file and run it. It installs Python, PyTorch (CUDA or CPU, chosen from your NVIDIA driver), napari and tomopari into its own folder, then opens napari with the plugin. Later runs start straight away.

- **Windows 10/11:** [tomopari_launcher.bat](https://raw.githubusercontent.com/obandomarcos/ToMoDL/main/tomopari/tomopari_launcher.bat), then double-click it.
- **Linux:** [tomopari_launcher.sh](https://raw.githubusercontent.com/obandomarcos/ToMoDL/main/tomopari/tomopari_launcher.sh), then run `bash tomopari_launcher.sh`.

Run it with `--reinstall` to rebuild the environment, for example after updating the source. A GPU needs the NVIDIA driver, which the launcher does not install. Inside a copy of this repository the launcher installs that copy; otherwise it downloads the `main` branch into `tomopari` in your home folder.

### From source with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/obandomarcos/ToMoDL.git
cd ToMoDL/tomopari
uv venv --python 3.13
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install torch==2.12.0 --torch-backend=auto
uv pip install "napari[pyside6,optional]" "dask[array]" -e .
napari -w tomopari
```

`--torch-backend=auto` picks the CUDA or CPU build of PyTorch for your machine.

tomopari is also on [PyPI](https://pypi.org/project/tomopari) and the [napari hub](https://napari-hub.org/plugins/tomopari); the released version can be older than this repository.

## 🚀 Usage

1. **Load the projections.** Go to **File → Open Files as Stack...** and open the projections of a parallel-beam scan, in angle order. The stack has the shape `(N_angles, H, W)`: one image of height `H` and width `W` per angle.

2. **Open the plugin** from **Plugins → tomopari** (already open if you started with `napari -w tomopari`).

3. **Select the input.** Pick the stack in the list and click **Select image layer**. The line below shows the name and size of the selection.

Then use one of the two tabs. Settings that have no effect with the current choices are greyed out.

### 🔹 Basic Mode

| Setting | What it does | Default |
|---|---|---|
| **Method** | **FBP GPU / FBP CPU**: filtered backprojection with [QBI_radon]. **TOMODL GPU / TOMODL CPU**: the deep unrolled network of the [ToMoDL-paper]. **TWIST CPU**: iterative reconstruction with total-variation regularization. | FBP GPU |
| **FAST mode** | Shown for TOMODL: the faster U-Net version. | off |
| **Compression** | Detector width of the reconstruction: **HIGH** 128 px, **MEDIUM** 256 px, **LOW** 512 px, **NO** full size. | LOW |
| **Smoothing** | ToMoDL iterations: **LOW** 2, **MEDIUM** 4, **HIGH** 6. | MEDIUM |
| **Rotation axis** | **Vertical**: the axis is parallel to `H`. **Horizontal**: parallel to `W`. | Vertical |
| **Half rotation (0-180°)** | Tick for scans over 180°, leave unticked for 360°. | off |
| **Automatic axis alignment** | Finds the rotation axis and centres it, see [below](#-axis-alignment). | off |

### 🔹 Advanced Mode

**Method**

| Setting | What it does | Default |
|---|---|---|
| **Method**, **FAST mode** | As in Basic Mode. | FBP GPU |
| **Smoothing level** | Number of ToMoDL iterations. | 2 |
| **FBP filter** | RAMP, SHEPPLOGAN, COSINE, HAMMING, HANN or NO filter. | RAMP |
| **Resize volume**, **Reconstruction size** | Size of the reconstructed slices in pixels. Untick to keep the detector width. | on, 128 |
| **Clip to circle** | Keep the reconstruction inside the inscribed circle. | on |

**Geometry**

| Setting | What it does | Default |
|---|---|---|
| **Rotation axis**, **Half rotation**, **Automatic axis alignment** | As in Basic Mode. | |
| **Manual axis alignment**, **Axis shift (px)** | Shifts the detector (along `W` when the axis is vertical, `H` when horizontal), in pixels of the reconstruction size. Negative values move toward lower pixel indices. After an automatic alignment the box shows the value found. | off, 0 |
| **Flat-field correction** | For bright-field (transmission) data: reconstructs the absorbance, `-log(I / flat)`, with `flat` estimated from the corners of the first projection. Leave it off for fluorescence. | off |

**Slices and output**

| Setting | What it does | Default |
|---|---|---|
| **Full volume / One slice / Slices** | All slices, only slice **Slice #**, or slices 0 to **Slice #**. | Full volume |
| **Batch size** | Slices processed together by **FBP GPU** and **TOMODL GPU**; lower it if the GPU runs out of memory. **TOMODL GPU** uses at most 8 slices up to 512 px, 4 up to 1024 px and 1 above. The other methods choose this themselves. | 32 |
| **Invert colors** | Invert the grey values of the result. | off |
| **16-bit conversion** | Convert the 32-bit result to 16-bit, which renders much faster in 3D. | on |

### 🎯 Axis alignment

**Automatic axis alignment** uses the Fourier method of [Vo-method], for scans over 180° or 360° (set **Half rotation** accordingly). It searches up to ±20% of the detector width.

When the axis is shifted, automatically or by hand, and the volume is resized (always in Basic Mode, unless compression is **NO**), the detector is widened instead of cut on one side, so an object far from the centre is kept whole. Each pixel of the reconstruction then covers a slightly larger part of the object.

### ▶️ Reconstruct

The settings are locked while the reconstruction runs. The result is added as a new layer, `basic_<name>` or `advanced_<name>`, and the line under the progress bar shows the run time, or the error.

## 🤝 Contributing

Contributions are very welcome. Tests can be run with [tox], please ensure
the coverage at least stays the same before you submit a pull request.

To run only the tests, from the `tomopari` folder:

```bash
uv pip install pytest
pytest src/tomopari/_tests
```

## 📜 License

Distributed under the terms of the [MIT] license,
"tomopari" is free and open source software

## 🐛Issues

If you encounter any problems, please [file an issue] along with a detailed description.

[napari]: https://github.com/napari/napari
[Cookiecutter]: https://github.com/audreyr/cookiecutter
[@napari]: https://github.com/napari
[MIT]: http://opensource.org/licenses/MIT
[BSD-3]: http://opensource.org/licenses/BSD-3-Clause
[GNU GPL v3.0]: http://www.gnu.org/licenses/gpl-3.0.txt
[GNU LGPL v3.0]: http://www.gnu.org/licenses/lgpl-3.0.txt
[Apache Software License 2.0]: http://www.apache.org/licenses/LICENSE-2.0
[Mozilla Public License 2.0]: https://www.mozilla.org/media/MPL/2.0/index.txt
[cookiecutter-napari-plugin]: https://github.com/napari/cookiecutter-napari-plugin

[QBI_radon]: https://github.com/QBioImaging/QBI_radon
[Vo-method]: https://doi.org/10.1364/OE.22.019078
[ToMoDL-paper]: https://doi.org/10.1038/s41598-023-47650-3
[napari]: https://github.com/napari/napari
[tox]: https://tox.readthedocs.io/en/latest/
[pip]: https://pypi.org/project/pip/
[PyPI]: https://pypi.org/
