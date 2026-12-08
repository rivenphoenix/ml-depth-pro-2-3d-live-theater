#!/usr/bin/env bash
# Removes Depth Pro 2 — 3D Live Theater: the app-menu shortcut and (after asking) this folder.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
rm -f "$HOME/.local/share/applications/depthpro2-3d-live-theater.desktop"
echo "Removed the app-menu shortcut."
read -r -p "Also delete $HERE (app, downloaded model, and your rendered videos in app/outputs)? [y/N] " ans
if [ "${ans,,}" = "y" ]; then
  cd /; rm -rf -- "$HERE"; echo "Deleted $HERE."
else
  echo "Kept $HERE."
fi
