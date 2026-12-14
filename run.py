#!/usr/bin/env python3
"""Standalone desktop entrypoint for Depth Pro 2 — 3D Live Theater (Tkinter/CustomTkinter)."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from modules.ui import launch_desktop_app


if __name__ == "__main__":
    import os

    if (
        sys.platform not in ("win32", "darwin")
        and not os.environ.get("DISPLAY")
        and "--download-models" not in sys.argv
    ):
        print(
            "Depth Pro 2 — 3D Live Theater needs a graphical desktop session (X11 or XWayland).\n"
            "No DISPLAY is set, so there is no screen to open the window on.",
            file=sys.stderr,
        )
        sys.exit(1)
    if "--download-models" in sys.argv:
        from video_pipeline import download_all_models

        download_all_models(progress_cb=lambda _f, m: print(m, flush=True))
    else:
        launch_desktop_app()
