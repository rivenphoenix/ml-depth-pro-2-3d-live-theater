#!/usr/bin/env bash
# Rebuilds DepthPro2SBS-x86_64.AppImage from DepthPro2SBS.AppDir
set -euo pipefail
cd "$(dirname "$0")"
rm -f app.squashfs DepthPro2SBS-x86_64.AppImage
mksquashfs DepthPro2SBS.AppDir app.squashfs -root-owned -noappend -comp gzip -quiet
cat runtime-x86_64 app.squashfs > DepthPro2SBS-x86_64.AppImage
chmod +x DepthPro2SBS-x86_64.AppImage
rm app.squashfs
echo "Built $(pwd)/DepthPro2SBS-x86_64.AppImage"
