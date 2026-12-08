#!/usr/bin/env bash
# Builds the portable Linux release of Depth Pro 2 — 3D Live Theater.
# Everything is created inside build/ and dist/ of this repo. It never modifies your conda
# installation's envs, its package cache, ~/.condarc, pip config or user site-packages.
#
#   packaging/build_portable.sh            # full build
#   CONDA=/path/to/conda packaging/build_portable.sh
set -euo pipefail
REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
BUILD="$REPO/build"; DIST="$REPO/dist"
NAME="DepthPro2-3D-Live-Theater"
STAGE="$DIST/$NAME"; REL="$DIST/release"
CONDA="${CONDA:-$HOME/miniconda3/bin/conda}"
ENV="$BUILD/env"; PY="$ENV/bin/python"

# ---- isolation ----
export CONDARC=/dev/null CONDA_PKGS_DIRS="$BUILD/pkgs" CONDA_REGISTER_ENVS=false CONDA_AUTO_UPDATE_CONDA=false
export PIP_CONFIG_FILE=/dev/null PIP_CACHE_DIR="$BUILD/pip-cache" PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
mkdir -p "$BUILD/pkgs" "$BUILD/pip-cache" "$BUILD/tools" "$DIST"
say() { printf '\n==> %s\n' "$*"; }

# ---- 1. bundled Python env (conda-forge: Python, smooth-font Tk, FFmpeg with NVENC + x264) ----
if [ ! -x "$PY" ]; then
  say "Creating the isolated env in $ENV"
  "$CONDA" create -y -p "$ENV" --override-channels -c conda-forge \
    "python=3.11" "tk=8.6.13=xft*" "ffmpeg=9.1.0=gpl*" pip
fi

# ---- 2. Python packages (pinned) + the depth_pro_2 library from this repo ----
say "Installing pinned packages"
"$PY" -m pip install --no-input -r "$REPO/packaging/requirements-portable.txt"
"$PY" -m pip install --no-input --no-deps --force-reinstall "$REPO"

# ---- 3. pack the env so it can be relocated (conda-pack) ----
if [ ! -d "$BUILD/tools/condapack/conda_pack" ]; then
  "$PY" -m pip install --no-input --target "$BUILD/tools/condapack" conda-pack
fi
say "Packing the env"
rm -f "$BUILD/python-env.tar"
PYTHONPATH="$BUILD/tools/condapack" "$PY" -m conda_pack.cli -p "$ENV" -o "$BUILD/python-env.tar" \
  --format tar --compress-level 0 --n-threads -1 --ignore-missing-files --force

# ---- 4. stage the release folder ----
say "Staging $STAGE"
rm -rf "$STAGE"; mkdir -p "$STAGE/python" "$STAGE/app" "$STAGE/models"
tar -xf "$BUILD/python-env.tar" -C "$STAGE/python"
rm -f "$BUILD/python-env.tar"   # 8 GB intermediate, no longer needed
cd "$REPO"
cp run.py app.py video_pipeline.py fast_depthpro2.py sbs_stereo.py README.md LICENSE LICENSE_MODEL ACKNOWLEDGEMENTS "$STAGE/app/"
mkdir -p "$STAGE/app/modules" "$STAGE/app/outputs"
find modules -maxdepth 1 -type f \( -name '*.py' -o -name '*.json' \) ! -name '*.bak*' -exec cp {} "$STAGE/app/modules/" \;
cp appimage/DepthPro2SBS.AppDir/depthpro2-sbs.png "$STAGE/app/icon.png"
cp packaging/launch.sh packaging/uninstall.sh "$STAGE/"
cp packaging/README-PORTABLE.txt "$STAGE/README.txt"
chmod +x "$STAGE/launch.sh" "$STAGE/uninstall.sh"

# ---- 4b. privacy scrub: no build-machine paths (home folder, username) in the release ----
say "Scrubbing build-machine paths"
NEUTRAL="/opt/DepthPro2-3D-Live-Theater/build-env"   # placeholder; conda-unpack swaps it for the real install path
: > "$STAGE/python/conda-meta/history"              # conda command log, not needed at runtime
for du in "$STAGE"/python/lib/python3.11/site-packages/depth_pro_2-*.dist-info/direct_url.json; do
  [ -f "$du" ] && printf '{"dir_info": {}, "url": "file:///DepthPro2-3D-Live-Theater/app"}' > "$du"
done
# Text files only (binaries must keep their byte length); conda-unpack and loaders.cache are the known ones.
grep -rlIF "$ENV" "$STAGE" 2>/dev/null | while IFS= read -r f; do sed -i "s|$ENV|$NEUTRAL|g" "$f"; done
find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} +   # .pyc files embed absolute paths
rm -rf "$STAGE/python/var/cache/fontconfig"/*                        # lists this machine's font folders; rebuilt on first run
# Guard: fail the build if the home folder still appears anywhere (text or binary).
LEAKS="$(grep -rlF "$HOME" "$STAGE" 2>/dev/null || true)"
if [ -n "$LEAKS" ]; then
  echo "ERROR: build-machine paths still present in:" >&2; echo "$LEAKS" >&2; exit 1
fi
echo "No build-machine paths in the release."

if [ "${SKIP_COMPRESS:-0}" = 1 ]; then say "Staged only (SKIP_COMPRESS=1): $STAGE"; exit 0; fi

# ---- 5. compress into GitHub-sized parts (< 2 GB each) + installer + checksums ----
say "Compressing (zstd -17, multi-threaded; this takes a while)"
rm -rf "$REL"; mkdir -p "$REL"
tar -C "$DIST" -cf - "$NAME" | zstd -17 -T0 -q -c | split -b 1900M -d -a 2 - "$REL/$NAME-linux-x86_64.tar.zst.part-"
cp packaging/install.sh "$REL/"; chmod +x "$REL/install.sh"
(cd "$REL" && sha256sum "$NAME"-linux-x86_64.tar.zst.part-* > SHA256SUMS)
say "Release files in $REL:"; ls -la "$REL"
