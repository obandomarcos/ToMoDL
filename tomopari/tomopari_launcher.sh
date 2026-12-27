#!/usr/bin/env bash
# ============================================================================
# Tomopari launcher (Linux): install and start napari with Tomopari
#
# Works on a new machine. It:
#   1. installs the missing system packages (curl, unzip and the libraries Qt
#      needs) with the system package manager (asks for sudo),
#   2. uses the Tomopari source it is in, else downloads it,
#   3. creates a Python 3.13 environment (.venv) with uv,
#   4. installs PyTorch (CUDA or CPU, chosen from the NVIDIA driver), napari
#      and Tomopari,
#   5. downloads any missing model weights and launches napari with Tomopari.
# Later runs launch straight away.
#
# Without a terminal, in the Files app: right-click this file, make it executable
# in Properties (once), then right-click -> "Run as a Program".
#
# No uv cache is left behind: uv works in <tomopari folder>/.uv-cache, which is
# deleted after the installation.
#
# Outside a checkout, the source goes into ~/tomopari. To start again from
# nothing, delete that folder.
#
# Usage:   bash tomopari_launcher.sh [--reinstall] [napari arguments...]
#            --reinstall  rebuild the environment (also after a source update)
# Env:     TOMOPARI_REPO, TOMOPARI_REF  GitHub repository and branch to download
#                                       instead of the default
#          TOMOPARI_PYTHON=3.13         Python version of the environment
#          TOMOPARI_SETUP_ONLY=1        install, but do not start napari
#
# A GPU needs the NVIDIA driver; this script does not install it.
# ============================================================================
set -euo pipefail

NAPARI_SPEC="napari[pyside6,optional]"
# 1.8.8 keeps its sampling grids between calls, which the speed relies on
RADON_SPEC="qbi-radon==1.8.8"
# the versions the reference outputs of the tests hold for
TORCH_SPEC="torch==2.12.0"
CV_SPEC="opencv-python-headless==5.0.0.93"
PYTHON_VERSION="${TOMOPARI_PYTHON:-3.13}"
REPO="${TOMOPARI_REPO:-obandomarcos/ToMoDL}"
REF="${TOMOPARI_REF:-main}"
WEIGHTS=(
    tomodl100_state_dict.ckpt tomodl500_sd.ckpt
    tomodl128_Unet_sd.ckpt tomodl256_Unet_sd.ckpt tomodl512_Unet_sd.ckpt
)

reinstall=0
if [[ "${1:-}" == "--reinstall" ]]; then
    reinstall=1
    shift
fi

download_dir=""
cache_dir=""   # set only while installing
remove_cache() {
    if [[ -n "$cache_dir" ]]; then rm -rf -- "$cache_dir"; fi
}
on_exit() {
    local status=$?
    if [[ -n "$download_dir" ]]; then rm -rf -- "$download_dir"; fi
    remove_cache
    # a window opened by double-click would close before the message is read
    if [[ $status -ne 0 && -t 0 ]]; then
        echo
        echo "Tomopari could not start. See the message above."
        read -r -p "Press Enter to close this window." || true
    fi
}
trap on_exit EXIT

is_tomopari_dir() {
    [[ -f "$1/setup.py" && -f "$1/src/tomopari/napari.yaml" ]]
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$HOME/tomopari"
for candidate in "$script_dir" "$script_dir/tomopari" "$PWD"; do
    if is_tomopari_dir "$candidate"; then
        project_dir="$candidate"
        break
    fi
done

venv_dir="$project_dir/.venv"
python_exe="$venv_dir/bin/python"
marker="$venv_dir/.tomopari_installed"

# The weights come with the source. Fetch those that are missing or are only a
# placeholder (a few bytes).
fetch_weights() {
    local folder="$project_dir/src/tomopari/processors" name path
    for name in "${WEIGHTS[@]}"; do
        path="$folder/$name"
        if [[ -f "$path" && $(wc -c < "$path") -gt 100000 ]]; then continue; fi
        echo "Downloading model weights $name ..."
        if curl -fL --retry 3 -o "$path.part" \
            "https://raw.githubusercontent.com/$REPO/$REF/tomopari/src/tomopari/processors/$name" \
            && [[ $(wc -c < "$path.part") -gt 100000 ]]; then
            mv -f "$path.part" "$path"
        else
            rm -f "$path.part"
            echo "[WARN] Could not download $name; ToMoDL needs it. The next start tries again."
        fi
    done
}

launch() {
    fetch_weights
    if [[ "${TOMOPARI_SETUP_ONLY:-0}" == "1" ]]; then
        echo "Setup finished (TOMOPARI_SETUP_ONLY=1)."
        exit 0
    fi
    echo "Launching napari with Tomopari... (keep this window open)"
    "$python_exe" -m napari -w tomopari "$@"
    exit $?
}

# Already installed? Launch straight away.
if [[ $reinstall -eq 0 && -f "$marker" && -x "$python_exe" ]] \
    && "$python_exe" -c "import napari, torch, tomopari" >/dev/null 2>&1; then
    launch "$@"
fi

# ---------------------------------------------------------------------------
# 1. System packages a new machine may lack
# ---------------------------------------------------------------------------
# Run as administrator; on a desktop the password is asked in a dialog window.
as_root() {
    if [[ $(id -u) -eq 0 ]]; then
        "$@"
    elif [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v pkexec >/dev/null 2>&1; then
        pkexec "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        echo "Error: run this once as root, or install: $*" >&2
        return 1
    fi
}

# "library file:Debian package", for what Qt loads at start-up
QT_LIBRARIES=(
    libGL.so.1:libgl1 libEGL.so.1:libegl1 libfontconfig.so.1:libfontconfig1
    libdbus-1.so.3:libdbus-1-3 libglib-2.0.so.0:libglib2.0-0
    libxkbcommon-x11.so.0:libxkbcommon-x11-0 libxcb-cursor.so.0:libxcb-cursor0
    libxcb-icccm.so.4:libxcb-icccm4 libxcb-keysyms.so.1:libxcb-keysyms1
    libxcb-shape.so.0:libxcb-shape0 libxcb-image.so.0:libxcb-image0
    libxcb-render-util.so.0:libxcb-render-util0
)

# Everything in one go, so the password is asked only once.
install_system_packages() {
    local missing=() command libraries entry
    for command in curl unzip; do
        command -v "$command" >/dev/null 2>&1 || missing+=("$command")
    done
    if command -v apt-get >/dev/null 2>&1; then
        libraries="$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null || true)"
        for entry in "${QT_LIBRARIES[@]}"; do
            [[ "$libraries" == *"${entry%%:*}"* ]] || missing+=("${entry#*:}")
        done
        if [[ ${#missing[@]} -gt 0 ]]; then
            echo "Installing system packages: ${missing[*]}"
            # a new system may be updating itself: wait for it to finish
            as_root sh -c "apt-get update && apt-get -o DPkg::Lock::Timeout=900 install -y ca-certificates ${missing[*]}"
        fi
        return 0
    fi
    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "Installing system packages: ${missing[*]}"
        if command -v dnf >/dev/null 2>&1; then
            as_root dnf install -y "${missing[@]}" xcb-util-cursor
        elif command -v pacman >/dev/null 2>&1; then
            as_root pacman -Sy --needed --noconfirm "${missing[@]}" xcb-util-cursor
        elif command -v zypper >/dev/null 2>&1; then
            as_root zypper install -y "${missing[@]}" libxcb-cursor0
        else
            echo "Error: unknown package manager. Please install: ${missing[*]}" >&2
            exit 1
        fi
    fi
}
install_system_packages

# ---------------------------------------------------------------------------
# 2. Download the source if there is none
# ---------------------------------------------------------------------------
if [[ ! -d "$project_dir" ]]; then
    # keep extraction on the same filesystem as the destination
    download_dir="$(mktemp -d "$(dirname "$project_dir")/.tomopari-download.XXXXXX")"
    echo "Downloading Tomopari ($REPO, $REF)..."
    curl -fL --retry 3 "https://github.com/$REPO/archive/$REF.zip" -o "$download_dir/source.zip"
    unzip -q "$download_dir/source.zip" -d "$download_dir"
    extracted=("$download_dir"/*/tomopari)
    if ! is_tomopari_dir "${extracted[0]}"; then
        echo "Error: $REPO ($REF) has no tomopari folder." >&2
        exit 1
    fi
    mv "${extracted[0]}" "$project_dir"
fi
if ! is_tomopari_dir "$project_dir"; then
    echo "Error: $project_dir is not a Tomopari source folder." >&2
    exit 1
fi

cd "$project_dir"
echo "Setting up Tomopari with Python $PYTHON_VERSION in $venv_dir ..."

# ---------------------------------------------------------------------------
# 3. uv and the virtual environment
# ---------------------------------------------------------------------------
# Include uv's default install directory, including on subsequent script runs.
export PATH="$HOME/.local/bin:$PATH"
# an old uv cannot choose the PyTorch build by itself
if ! command -v uv >/dev/null 2>&1 || ! uv pip install --help | grep -q -- --torch-backend; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    hash -r
fi

if [[ $reinstall -eq 1 ]]; then
    rm -rf -- "$venv_dir"
fi
rm -f "$marker"
# A cache of our own, deleted afterwards. Same disk as the environment, so the
# files are hard-linked, not copied, and stay when the cache is removed.
cache_dir="$project_dir/.uv-cache"
export UV_CACHE_DIR="$cache_dir"
export UV_LINK_MODE=hardlink   # a symlink would break with the cache deleted
uv venv --python "$PYTHON_VERSION" --allow-existing "$venv_dir"
uv_pip=(uv pip install --python "$python_exe")

# ---------------------------------------------------------------------------
# 4. PyTorch, napari and Tomopari (from source)
# ---------------------------------------------------------------------------
echo "Installing PyTorch (a large download)..."
if ! "${uv_pip[@]}" "$TORCH_SPEC" --torch-backend=auto; then
    echo "[WARN] No $TORCH_SPEC for this machine; installing the newest PyTorch that fits."
    "${uv_pip[@]}" torch --torch-backend=auto
fi

echo "Installing napari and Tomopari..."
"${uv_pip[@]}" "$NAPARI_SPEC" "$RADON_SPEC" "$CV_SPEC" "dask[array]" -e "$project_dir"

"$python_exe" - <<'PY'
import torch
import tomopari
if torch.cuda.is_available():
    print("[OK] PyTorch uses the GPU:", torch.cuda.get_device_name(0))
else:
    print("[INFO] No usable NVIDIA GPU: Tomopari runs on the CPU.")
PY

touch "$marker"
remove_cache
echo "Installation complete."
launch "$@"
