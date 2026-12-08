#!/usr/bin/env bash
# Depth Pro 2 — 3D Live Theater (portable Linux build) launcher.
# Runs only the bundled Python in ./python — nothing from the system Python, conda or pip is used.
# Models, outputs, settings and logs all stay inside this folder.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
PY="$HERE/python/bin/python"
APP="$HERE/app"

fail() {
  echo "3D Live Theater: $1" >&2
  if command -v zenity >/dev/null 2>&1; then zenity --error --title="Depth Pro 2 — 3D Live Theater" --text="$1" 2>/dev/null || true
  elif command -v notify-send >/dev/null 2>&1; then notify-send "Depth Pro 2 — 3D Live Theater" "$1" || true; fi
  exit 1
}

[ -x "$PY" ] || fail "The bundled Python is missing ($PY). Re-extract the release."
[ -f "$APP/run.py" ] || fail "The app files are missing ($APP). Re-extract the release."
[ -n "${DISPLAY:-}" ] || fail "No graphical desktop session (DISPLAY is not set)."

# Fix the bundled Python's internal paths the first time it runs from this location.
if [ -x "$HERE/python/bin/conda-unpack" ] && [ ! -f "$HERE/python/.unpacked" ]; then
  "$HERE/python/bin/python" "$HERE/python/bin/conda-unpack" >/dev/null 2>&1 && touch "$HERE/python/.unpacked" || true
fi

# Isolation: ignore any user/system Python settings.
unset PYTHONHOME PYTHONPATH PYTHONSTARTUP CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV APPDIR APPIMAGE
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
# Relocation-safe paths (the folder can be moved without breaking these).
export TCL_LIBRARY="$HERE/python/lib/tcl8.6" TK_LIBRARY="$HERE/python/lib/tk8.6"
[ -f "$HERE/python/ssl/cacert.pem" ] && export SSL_CERT_FILE="$HERE/python/ssl/cacert.pem"
[ -f "$HERE/python/etc/fonts/fonts.conf" ] && export FONTCONFIG_FILE="$HERE/python/etc/fonts/fonts.conf"
# Model weights download into ./models (like portable ComfyUI), never ~/.cache.
export TORCH_HOME="$HERE/models"
export HF_HOME="$HERE/models/huggingface"
# Caches stay in this folder too (GPU kernels, fonts, matplotlib), so nothing lands in ~.
export XDG_CACHE_HOME="$HERE/cache"
export TRITON_CACHE_DIR="$HERE/cache/triton" TORCHINDUCTOR_CACHE_DIR="$HERE/cache/inductor"
export MPLCONFIGDIR="$HERE/cache/matplotlib"
# Use the bundled ffmpeg / ffplay.
export SBS_FFMPEG="$HERE/python/bin/ffmpeg" SBS_FFPLAY="$HERE/python/bin/ffplay"
export PATH="$HERE/python/bin:$PATH"

mkdir -p "$HERE/models" "$HERE/app/logs" "$HERE/cache"
cd "$APP"
ENTRY="run.py"; ARGS=()
for a in "$@"; do
  if [ "$a" = "--gradio" ]; then ENTRY="app.py"; else ARGS+=("$a"); fi
done
if [ -t 1 ]; then
  exec "$PY" "$ENTRY" "${ARGS[@]}"
else
  exec "$PY" "$ENTRY" "${ARGS[@]}" >>"$HERE/app/logs/launcher.log" 2>&1
fi
