"""Centralized application state and configuration for Depth Pro 2 — 3D Live Theater.

Keeping all settings and runtime handles here makes it easy to plug in additional
desktop-only modules later (e.g. live webcam / X11 window capture, VR monitor output,
preset persistence, or batch queues).
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from sbs_stereo import StereoConfig
from video_pipeline import DepthConfig, OutputConfig, VideoInfo

APP_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = APP_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_FILE = APP_DIR / "settings.json"

# Every launch starts on Max Quality (Depth Pro 2 H) at the 640px "Balanced" live depth tier.
# Keep in sync with QUALITY_PRESET in modules/ui.py.
STARTUP_DEFAULTS: dict[str, object] = {
    "model_name": "depthpro2-h",
    "inference_max_dim": 0,
    "temporal_mode": "buffered",
    "window": 4,
    "overlap": 1,
    "precision": "fp16",
    "crf": 14,
    "live_window_frames": 2,
    "live_depth_dim": 640,
}


@dataclass
class AppSettings:
    """User-editable settings shared across preview, render, and future live modules."""

    # Stereo / SBS settings
    sbs_format: str = "full_sbs"
    depth_mode: str = "adaptive"
    stereo_strength_pct: float = 3.0
    ipd_mm: float = 65.0
    pop_out: float = 0.35
    depth_gamma: float = 2.0
    max_disparity_pct: float = 4.5
    warp_mode: str = "symmetric"
    fill_method: str = "mirror"
    edge_mode: str = "crop"

    # Depth Pro 2 settings (Max Quality H — the only model the app uses)
    model_name: str = "depthpro2-h"
    inference_max_dim: int = 0
    temporal_mode: str = "buffered"
    window: int = 4
    overlap: int = 1
    precision: str = "fp16"

    # FFmpeg output settings
    encoder: str = field(default_factory=lambda: "h264_nvenc" if torch.cuda.is_available() else "libx264")
    crf: int = 14
    frame_skip: int = 1
    keep_audio: bool = True
    save_depth_video: bool = False

    # UI preferences
    preview_view: str = "SBS"  # "SBS" | "Anaglyph" | "Depth" | "Original"
    auto_preview: bool = False
    live_render_preview: bool = True
    fullscreen_aspect: str = "fit"  # "fit" (exact 1:1 per eye) | "fill" | "half_sbs"
    show_live_hud: bool = True
    hide_focus_tip: bool = False  # "Don't show again" on the Esc / F10 tip before window fullscreen

    # Live window / webcam SBS passthrough settings (always starts at the 640px tier)
    live_depth_dim: int = 640
    live_window_frames: int = 2
    crop_top_pct: float = 0.0
    crop_bottom_pct: float = 0.0
    crop_left_pct: float = 0.0
    crop_right_pct: float = 0.0

    def to_stereo_config(self) -> StereoConfig:
        return StereoConfig(
            sbs_format=self.sbs_format,  # type: ignore[arg-type]
            depth_mode=self.depth_mode,  # type: ignore[arg-type]
            stereo_strength_pct=float(self.stereo_strength_pct),
            ipd_mm=float(self.ipd_mm),
            pop_out=float(self.pop_out),
            depth_gamma=float(self.depth_gamma),
            max_disparity_pct=float(self.max_disparity_pct),
            warp_mode=self.warp_mode,  # type: ignore[arg-type]
            fill_method=self.fill_method,  # type: ignore[arg-type]
            edge_mode=self.edge_mode,  # type: ignore[arg-type]
        )

    def to_depth_config(self) -> DepthConfig:
        return DepthConfig(
            model_name=self.model_name,
            precision=self.precision,  # type: ignore[arg-type]
            mode=self.temporal_mode,  # type: ignore[arg-type]
            window=int(self.window),
            overlap=int(self.overlap),
            inference_max_dim=int(self.inference_max_dim),
        )

    def to_output_config(self, start_sec: float = 0.0, max_duration_sec: float = 0.0) -> OutputConfig:
        return OutputConfig(
            encoder=self.encoder,  # type: ignore[arg-type]
            crf=int(self.crf),
            preset="fast",
            frame_skip=int(self.frame_skip),
            start_sec=float(start_sec),
            max_duration_sec=float(max_duration_sec),
            keep_audio=bool(self.keep_audio),
            save_depth_video=bool(self.save_depth_video),
        )

    def save(self, path: Path = SETTINGS_FILE) -> None:
        try:
            path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        except Exception:
            pass

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "AppSettings":
        if not path.exists():
            return cls(**STARTUP_DEFAULTS)  # type: ignore[arg-type]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
            filtered = {k: v for k, v in data.items() if k in valid_fields}
            # Always start fresh sessions on Max Quality (H) at the 640px live tier
            filtered.update(STARTUP_DEFAULTS)
            return cls(**filtered)
        except Exception:
            return cls(**STARTUP_DEFAULTS)  # type: ignore[arg-type]


class RuntimeState:
    """Mutable runtime state for the active video, preview cache, and render worker."""

    def __init__(self) -> None:
        self.settings: AppSettings = AppSettings.load()
        self.video_path: str | None = None  # the user picks a video (no bundled sample)
        self.video_info: VideoInfo | None = None
        self.current_frame: int = 0
        self.range_start_frame: int = 0
        self.range_end_frame: int = 0

        # Last rendered preview images (RGB numpy arrays) so switching tabs is instant
        self.last_original_img = None
        self.last_left_img = None
        self.last_right_img = None
        self.last_sbs_img = None
        self.last_anaglyph_img = None
        self.last_depth_img = None
        self.last_output_video: str | None = None

        # Background task synchronization
        self.cancel_event = threading.Event()
        self.is_rendering: bool = False
        self.is_previewing: bool = False
        self.lock = threading.Lock()


STATE = RuntimeState()
