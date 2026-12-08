Depth Pro 2 — 3D Live Theater  (portable Linux build)
by Riven Phoenix — www.AlienThink.com

Real-time 2D -> 3D side-by-side (SBS) for VR headsets and AR glasses, using Apple's
Depth Pro 2 depth model. Stream any window or webcam live in 3D, or convert video files.

REQUIREMENTS
  - 64-bit Linux desktop (X11, or Wayland with XWayland)
  - NVIDIA RTX GPU (20, 30, 40 or 50 series) with driver 570 or newer, 8 GB VRAM recommended
  - About 14 GB of free disk space (app ~10 GB + depth model 3.4 GB)

START
  - From your app menu: "Depth Pro 2 — 3D Live Theater"
  - Or run:  ./launch.sh
  - First launch offers to download the depth model (3.4 GB) into ./models.

EVERYTHING STAYS IN THIS FOLDER
  python/        bundled Python, PyTorch (CUDA 12.8), FFmpeg — nothing is installed system-wide
  app/           the application; rendered videos go to app/outputs, logs to app/logs
  models/        downloaded model weights

KEYS IN FULLSCREEN
  Press H to show every keyboard shortcut. Esc exits fullscreen.
  F10 sends your keyboard to the window you are streaming (press F10 again to take it back).

TROUBLESHOOTING
  - Logs: app/logs/app.log and app/logs/launcher.log
  - Run ./launch.sh from a terminal to see messages directly.
  - "very slow / CPU": update your NVIDIA driver to 570 or newer.

UNINSTALL
  ./uninstall.sh   (removes the menu shortcut, then asks before deleting this folder)

Depth Pro 2 is by Apple; see app/LICENSE and app/LICENSE_MODEL for its licenses.
