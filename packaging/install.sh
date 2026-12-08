#!/usr/bin/env bash
# Installer for Depth Pro 2 — 3D Live Theater (portable Linux build).
# Put this script in the same folder as the downloaded .part files and run:   bash install.sh
# Options:  --dir <folder>   install location (default: ~/DepthPro2-3D-Live-Theater)
#           --no-shortcut    don't add the app-menu shortcut
# Needs no root and changes nothing outside the install folder except the menu shortcut.
set -euo pipefail
NAME="DepthPro2-3D-Live-Theater"
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
DEST="$HOME/$NAME"
SHORTCUT=1
while [ $# -gt 0 ]; do
  case "$1" in
    --dir) DEST="$(readlink -m "$2")"; shift 2 ;;
    --no-shortcut) SHORTCUT=0; shift ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\n==> %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ] || die "This build is for 64-bit Linux (x86_64) only."
for t in tar zstd sha256sum; do command -v "$t" >/dev/null 2>&1 || die "'$t' is required. Install it (e.g. 'sudo apt install $t') and run again."; done

shopt -s nullglob
PARTS=("$HERE/$NAME"-linux-x86_64.tar.zst.part-*)
[ ${#PARTS[@]} -gt 0 ] || die "No '$NAME-linux-x86_64.tar.zst.part-*' files found next to install.sh."

if [ -f "$HERE/SHA256SUMS" ]; then
  say "Checking the downloaded files"
  (cd "$HERE" && sha256sum --quiet -c SHA256SUMS) || die "A download is damaged or incomplete. Download the failing file(s) again."
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
  MAJOR="${DRV%%.*}"
  if [ -n "$MAJOR" ] && [ "$MAJOR" -lt 570 ] 2>/dev/null; then
    echo "WARNING: NVIDIA driver $DRV found; this build needs 570 or newer for GPU speed. It will still run, but on the CPU (very slow)."
  fi
else
  echo "WARNING: No NVIDIA driver found (nvidia-smi missing). The app needs an NVIDIA RTX GPU for real-time 3D."
fi

NEED_KB=$((14 * 1024 * 1024))
mkdir -p "$(dirname "$DEST")"
AVAIL_KB="$(df -Pk "$(dirname "$DEST")" | awk 'NR==2{print $4}')"
[ "$AVAIL_KB" -ge "$NEED_KB" ] || die "Not enough disk space in $(dirname "$DEST"): about 14 GB is needed (app + model)."

if [ -e "$DEST" ]; then
  [ -d "$DEST/app" ] || die "$DEST exists and isn't a previous install. Choose another folder with --dir."
  say "Updating the existing install in $DEST (your outputs, models and settings are kept)"
  KEEP="$(mktemp -d)"
  for k in models app/outputs app/settings.json; do [ -e "$DEST/$k" ] && mkdir -p "$KEEP/$(dirname "$k")" && mv "$DEST/$k" "$KEEP/$k"; done
  rm -rf "$DEST"
else
  KEEP=""
fi

say "Extracting to $DEST (this takes a minute)"
mkdir -p "$DEST"
cat "${PARTS[@]}" | zstd -dc | tar -xf - -C "$DEST" --strip-components=1

if [ -n "$KEEP" ]; then
  for k in models app/outputs app/settings.json; do
    if [ -e "$KEEP/$k" ]; then rm -rf "$DEST/$k"; mkdir -p "$(dirname "$DEST/$k")"; mv "$KEEP/$k" "$DEST/$k"; fi
  done
  rm -rf "$KEEP"
fi

say "Preparing the bundled Python"
"$DEST/python/bin/python" "$DEST/python/bin/conda-unpack" && touch "$DEST/python/.unpacked"

if [ "$SHORTCUT" = 1 ]; then
  say "Adding the app-menu shortcut"
  APPS="$HOME/.local/share/applications"; mkdir -p "$APPS"
  cat > "$APPS/depthpro2-3d-live-theater.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Depth Pro 2 — 3D Live Theater
Comment=Real-time 2D to 3D side-by-side for VR and AR glasses
Exec="$DEST/launch.sh"
Icon=$DEST/app/icon.png
Terminal=false
Categories=AudioVideo;Video;Graphics;
StartupWMClass=Depthpro2sbs
DESKTOP
  command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" >/dev/null 2>&1 || true
fi

say "Done!"
echo "Start it from your app menu (\"Depth Pro 2 — 3D Live Theater\") or run:"
echo "    $DEST/launch.sh"
echo "On first launch it offers to download the 3.4 GB depth model into $DEST/models."
