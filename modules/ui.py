"""Standalone CustomTkinter desktop UI for Depth Pro 2 — 3D Live Theater.

Native desktop application (no browser required) providing:
  - Instant GPU stereo previewing (~49 ms cached stereo re-warp on slider changes)
  - Interactive timeline scrubbing & Start/End clip range selection
  - Borderless fullscreen 3D preview & live Depth Pro 2 streaming playback (no title bar)
    with exact per-eye aspect ratio at any resolution (1920x1080, 3840x1080, 3840x2160, etc.)
  - Streaming Depth Pro 2 + FFmpeg SBS MP4 rendering with preserved audio
"""

from __future__ import annotations

import gc
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import webbrowser
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Callable

import av
import cv2
import customtkinter as ctk
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageTk

from depth_pro_2 import upright
from fast_depthpro2 import LIVE_CUDA_GRAPH, FastLiveDepthStream
from modules.state import APP_DIR, OUTPUT_DIR, STATE, AppSettings
from modules.timeline import VideoTimeline
from modules.window_capture import (
    CameraStreamCapturer,
    CaptureSource,
    FAST_GRAB,
    GlobalHotkeyListener,
    ThreadedCaptureStream,
    WindowStreamCapturer,
    apply_crop_pct,
    focus_overlay_window,
    focus_window_under_overlay,
    get_monitor_geometry_for_point,
    list_all_live_sources,
    raise_window_no_focus,
)
from sbs_stereo import (
    TemporalDepthNormalizer,
    colorize_inverse_depth,
    compose_stereo_canvas_gpu,
    compose_stereo_output,
    compute_canvas_eye_size,
    output_dimensions,
    render_stereo_pair,
    render_stereo_pair_tensor,
)
from video_pipeline import (
    ENGINE,
    MODEL_NAME,
    convert_video_to_sbs,
    download_all_models,
    extract_frame_at_time,
    find_tool,
    is_model_downloaded,
    probe_video,
)

LOGGER = logging.getLogger("sbs_desktop")

THEME_PATH = Path(__file__).resolve().parent / "ui_theme.json"

FORMAT_MAP: list[tuple[str, str]] = [
    ("Full SBS (L|R, 2W×H — VR/AR Glasses)", "full_sbs"),
    ("Half SBS (L|R, W×H — 3D TV / YouTube)", "half_sbs"),
    ("Cross-Eye Full SBS (R|L, 2W×H)", "cross_eye_sbs"),
    ("Top-Bottom / Over-Under (W×2H)", "top_bottom"),
    ("Red-Cyan Anaglyph (2D Screen)", "anaglyph"),
]

INFER_RES_MAP: list[tuple[str, int]] = [
    ("Native Resolution (Sharpest)", 0),
    ("1280px (720p Depth — ~2.5× Faster)", 1280),
    ("960px (540p Depth — Low VRAM)", 960),
    ("1920px (1080p Cap for 4K)", 1920),
]

FILL_MAP: list[tuple[str, str]] = [
    ("Background Mirror (Best GPU)", "mirror"),
    ("Background Stretch (Fast GPU)", "stretch"),
    ("OpenCV Telea (CPU)", "telea"),
]

EDGE_MAP: list[tuple[str, str]] = [
    ("Auto-Crop (Clean Edges)", "crop"),
    ("Edge Fill (Full FOV)", "pad"),
]

WARP_MAP: list[tuple[str, str]] = [
    ("Symmetric (±½ Both Eyes)", "symmetric"),
    ("Left Eye Fixed", "left_fixed"),
]

ENCODER_MAP: list[tuple[str, str]] = [
    ("h264_nvenc (GPU Fast)", "h264_nvenc"),
    ("libx264 (CPU Universal)", "libx264"),
]

ASPECT_MODES: list[tuple[str, str]] = [
    ("fit", "Fit Aspect (Exact 1:1 per Eye)"),
    ("fill", "Fill Screen (Stretch Each Half)"),
    ("half_sbs", "Half-SBS (2× Horizontal Squeeze)"),
]

LIVE_DEPTH_MAP: list[tuple[str, int]] = [
    ("384px (1/6 Fastest)", 384),
    ("448px (2/6 Fast)", 448),
    ("512px (3/6 Smooth)", 512),
    ("640px (4/6 Balanced)", 640),
    ("768px (5/6 Sharp)", 768),
    ("960px (6/6 Max Detail)", 960),
]

# Live depth size tiers (Q W E R T Y = 384 -> 960). Startup default is 640px (R).
LIVE_SIZE_TIERS: list[tuple[int, str]] = [
    (384, "Fastest"),
    (448, "Fast"),
    (512, "Smooth"),
    (640, "Balanced"),
    (768, "Sharp"),
    (960, "Max Detail"),
]

LIVE_BTN_IDLE_TEXT = "Live Fullscreen  (Esc to exit)"

CROP_PCT_VALUES = ["0%", "3%", "5%", "8%", "10%", "12%", "15%", "20%", "25%"]

# The single quality preset: Max Quality (Depth Pro 2 H). Keep in sync with STARTUP_DEFAULTS
# in modules/state.py.
QUALITY_PRESET: dict[str, object] = {
    "short": "Max Quality (H)",
    "model_name": MODEL_NAME,
    "inference_max_dim": 0,
    "temporal_mode": "buffered",
    "window": 4,
    "overlap": 1,
    "precision": "fp16",
    "crf": 14,
}


def _live_tier_index(dim: int) -> int:
    for i, (d, _lbl) in enumerate(LIVE_SIZE_TIERS):
        if int(d) == int(dim):
            return i
    return 0


def _preset_tag(s: AppSettings) -> str:
    """'Max Quality (H)' while every render setting matches the preset, otherwise 'Custom'."""
    p = QUALITY_PRESET
    matches = (
        int(s.inference_max_dim) == int(p["inference_max_dim"])
        and s.temporal_mode == p["temporal_mode"]
        and int(s.window) == int(p["window"])
        and int(s.overlap) == int(p["overlap"])
        and s.precision == p["precision"]
        and int(s.crf) == int(p["crf"])
    )
    return str(p["short"]) if matches else "Custom"


def _label_for(mapping: list[tuple[str, object]], val: object) -> str:
    for lbl, v in mapping:
        if v == val:
            return lbl
    return mapping[0][0]


def _value_for(mapping: list[tuple[str, object]], lbl: str):
    for l, v in mapping:
        if l == lbl:
            return v
    return mapping[0][1]


def _aspect_label(mode: str) -> str:
    for m, lbl in ASPECT_MODES:
        if m == mode:
            return lbl
    return ASPECT_MODES[0][1]


def _open_with_system(path: str | Path) -> None:
    p = str(path)
    if os.name == "nt":
        os.startfile(p)  # type: ignore[attr-defined]
        return
    opener = shutil.which("xdg-open") or shutil.which("open")
    if opener:
        subprocess.Popen([opener, p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _play_video_fullscreen(path: str | Path) -> None:
    """Play a rendered SBS MP4 in looping borderless fullscreen (no title bar) with exact aspect ratio."""
    p = str(path)
    mpv = shutil.which("mpv")
    if mpv:
        subprocess.Popen(
            [mpv, "--fs", "--no-border", "--keepaspect=yes", "--loop-file=inf", p],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    ffplay = find_tool("ffplay")
    if ffplay:
        subprocess.Popen(
            [ffplay, "-fs", "-noborder", "-loop", "0", "-loglevel", "warning", p],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    vlc = shutil.which("vlc")
    if vlc:
        subprocess.Popen(
            [vlc, "--fullscreen", "--no-video-title-show", "--loop", p],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    _open_with_system(p)


def compose_stereo_canvas(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    canvas_w: int,
    canvas_h: int,
    aspect_mode: str = "fit",
    swap_eyes: bool = False,
) -> np.ndarray:
    """Compose Left & Right eyes onto an exact ``(canvas_h, canvas_w, 3)`` RGB image.

    Splits the live canvas into Left half ``[0 : half_w]`` and Right half ``[half_w : 2*half_w]``:
      - ``fit`` (default): Preserves exact native aspect ratio of each eye centered inside its
        own half — works identically at 3840x1080 (full 1920x1080 per eye), 3840x2160
        (exact 1920x1080 per eye centered vertically, zero squishing!), and 1920x1080.
      - ``fill``: Stretches each eye to fill its entire half ``(half_w, canvas_h)``.
      - ``half_sbs``: Fits each eye into virtual ``(canvas_w, canvas_h)`` and squeezes 2x
        horizontally for Half-SBS 3D TVs/modes that stretch horizontally.
    """
    if swap_eyes:
        left_rgb, right_rgb = right_rgb, left_rgb

    cw = max(4, int(canvas_w))
    ch = max(4, int(canvas_h))
    half_w = cw // 2
    ih, iw = left_rgb.shape[:2]

    if aspect_mode == "fill":
        tw, th = half_w, ch
    elif aspect_mode == "half_sbs":
        scale = min(cw / float(iw), ch / float(ih))
        virt_w = max(2, int(round(iw * scale)))
        virt_h = max(2, int(round(ih * scale)))
        tw = max(1, min(half_w, int(round(virt_w / 2.0))))
        th = max(1, min(ch, virt_h))
    else:
        # "fit": exact native aspect ratio centered inside each eye's half (zero squish!)
        scale = min(half_w / float(iw), ch / float(ih))
        tw = max(1, min(half_w, int(round(iw * scale))))
        th = max(1, min(ch, int(round(ih * scale))))

    left_rs = np.array(Image.fromarray(left_rgb).resize((tw, th), Image.Resampling.BILINEAR))
    right_rs = np.array(Image.fromarray(right_rgb).resize((tw, th), Image.Resampling.BILINEAR))

    canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
    ox = (half_w - tw) // 2
    oy = (ch - th) // 2

    canvas[oy : oy + th, ox : ox + tw] = left_rs
    canvas[oy : oy + th, half_w + ox : half_w + ox + tw] = right_rs
    return canvas


class AspectImageCanvas(tk.Canvas):
    """Flicker-free dark canvas rendering either a single image or exact-aspect stereo L|R."""

    def __init__(self, master, placeholder: str = "Select a video and click Preview", **kwargs):
        kwargs.setdefault("background", "#000000")
        kwargs.setdefault("highlightthickness", 1)
        kwargs.setdefault("highlightbackground", "#2b323d")
        super().__init__(master, **kwargs)
        self._placeholder = placeholder
        self._rgb: np.ndarray | None = None
        self._stereo_pair: tuple[np.ndarray, np.ndarray, str, bool] | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._photo_wh: tuple[int, int] = (0, 0)
        self._img_item: int | None = None
        self._txt_item: int | None = None
        self._overlay_lines: tuple[str, str] | None = None
        self._overlay_stereo: bool = False
        self._overlay_last_key: tuple | None = None
        self._overlay_items: list[int] = []
        # F9 A/B toggle: draw frames via MIT-SHM straight into this window (skips Tk PhotoImage).
        self.fast_blit: bool = True
        self._blitter = None
        self._fast_label: tuple[str, float] | None = None  # (text, show-until perf_counter)
        # Keyboard shortcut panel: (lines, show-until perf_counter or None = until hidden)
        self._help: tuple[list[str], float | None] | None = None
        self.bind("<Configure>", lambda _e: self._redraw())

    def _fast_blit_rgb(self, rgb_u8: np.ndarray, cw: int, ch: int) -> bool:
        """Draw via MIT-SHM. Returns False to fall back to the Tk path for this frame."""
        try:
            wid = int(self.winfo_id())
            if self._blitter is None or self._blitter._wid != wid:
                self.release_fast_blit()
                from modules.xshm import ShmWindowBlitter

                self._blitter = ShmWindowBlitter(wid)
        except Exception as exc:
            logging.getLogger("ui").warning("Fast SHM display unavailable: %s", exc)
            self.fast_blit = False
            return False
        # Drop Tk's image item so Tk never repaints a stale frame over ours.
        if self._img_item is not None:
            self.delete(self._img_item)
            self._img_item = None
            self._photo = None
        if self._txt_item is not None:
            self.delete(self._txt_item)
            self._txt_item = None
        ih, iw = rgb_u8.shape[:2]
        if self._fast_label is not None:
            text, until = self._fast_label
            if time.perf_counter() < until:
                halves = (iw // 4, iw * 3 // 4) if STATE.settings.preview_view == "SBS" else (iw // 2,)
                y = max(20, ih - 30)
                for cx in halves:
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    x0 = max(0, cx - tw // 2)
                    cv2.rectangle(rgb_u8, (x0 - 10, y - th - 10), (x0 + tw + 10, y + 10), (11, 15, 23), -1)
                    cv2.putText(rgb_u8, text, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (226, 232, 240), 2, cv2.LINE_AA)
            else:
                self._fast_label = None
        self._stamp_help(rgb_u8)
        return self._blitter.blit_rgb(rgb_u8, cw // 2 - iw // 2, ch // 2 - ih // 2)

    # ---- keyboard shortcut panel (stamped into frames on the fast path, Tk items otherwise) ----
    def set_help(self, lines: list[str] | None, until: float | None = None) -> None:
        self._help = (lines, until) if lines else None
        self._draw_help_tk()

    def help_visible(self) -> bool:
        if self._help is None:
            return False
        until = self._help[1]
        if until is not None and time.perf_counter() >= until:
            self._help = None
            return False
        return True

    def _help_halves(self, width: int) -> tuple[int, ...]:
        return (width // 4, width * 3 // 4) if STATE.settings.preview_view == "SBS" else (width // 2,)

    def _stamp_help(self, rgb_u8: np.ndarray) -> None:
        if not self.help_visible():
            return
        lines = self._help[0]  # type: ignore[index]
        ih, iw = rgb_u8.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        halves = self._help_halves(iw)
        eye_w = iw // len(halves)
        # Split "KEY   description" rows into two aligned columns (title / NOTE rows stay whole).
        rows: list[tuple[str, str]] = []
        for i, ln in enumerate(lines):
            if i == 0 or ln.startswith("NOTE") or "   " not in ln:
                rows.append((ln, ""))
            else:
                k, _, d = ln.partition("   ")
                rows.append((k.strip(), d.strip()))

        def _w(t: str, sc: float, th: int) -> int:
            return cv2.getTextSize(t, font, sc, th)[0][0] if t else 0

        def _layout(sc: float):
            th = max(1, int(round(sc * 1.4)))
            gap = int(24 * sc)
            key_w = max(_w(k, sc, th) for (k, d) in rows if d)
            width = max(max(_w(k, sc, th) for (k, d) in rows if not d), key_w + gap + max(_w(d, sc, th) for (k, d) in rows if d))
            return th, gap, key_w, width

        _, _, _, base_w = _layout(1.0)
        # Panel spans ~40% of one eye's width, so it stays readable without hiding the picture.
        scale = max(0.45, min(1.6, 0.4 * eye_w / max(1, base_w)))
        th, gap, key_w, text_w = _layout(scale)
        line_h = int(32 * scale) + 4
        pad = int(16 * scale) + 4
        box_w, box_h = text_w + 2 * pad, line_h * len(rows) + 2 * pad
        if box_h > ih - 20:
            k_fit = (ih - 20) / box_h
            scale *= k_fit
            th, gap, key_w, text_w = _layout(scale)
            line_h, pad = max(12, int(line_h * k_fit)), max(6, int(pad * k_fit))
            box_w, box_h = text_w + 2 * pad, line_h * len(rows) + 2 * pad
        y0 = max(10, (ih - box_h) // 2)
        for cx in halves:
            x0 = max(0, cx - box_w // 2)
            x1, y1 = min(iw - 1, x0 + box_w), min(ih - 1, y0 + box_h)
            cv2.rectangle(rgb_u8, (x0, y0), (x1, y1), (11, 15, 23), -1)
            cv2.rectangle(rgb_u8, (x0, y0), (x1, y1), (56, 189, 248), max(1, th - 1))
            for i, (k, d) in enumerate(rows):
                y = y0 + pad + int(line_h * 0.72) + i * line_h
                if i == 0:
                    color = (147, 197, 253)
                elif k.startswith("NOTE"):
                    color = (251, 191, 36)
                else:
                    color = (226, 232, 240)
                cv2.putText(rgb_u8, k, (x0 + pad, y), font, scale, color, th + (1 if i == 0 else 0), cv2.LINE_AA)
                if d:
                    cv2.putText(rgb_u8, d, (x0 + pad + key_w + gap, y), font, scale, (203, 213, 225), th, cv2.LINE_AA)

    def _draw_help_tk(self) -> None:
        self.delete("help")
        if not self.help_visible():
            return
        lines = self._help[0]  # type: ignore[index]
        cw = max(1, self.winfo_width())
        ch = max(1, self.winfo_height())
        line_h = 22
        box_w = max(len(ln) for ln in lines) * 8 + 36
        box_h = line_h * len(lines) + 20
        y0 = max(70, (ch - box_h) // 2)
        for cx in self._help_halves(cw):
            x0 = max(0, cx - box_w // 2)
            self.create_rectangle(x0, y0, x0 + box_w, y0 + box_h, fill="#0b0f17", outline="#38bdf8", tags="help")
            for i, ln in enumerate(lines):
                color = "#93c5fd" if i == 0 else ("#fbbf24" if ln.startswith("NOTE") else "#e2e8f0")
                self.create_text(x0 + 18, y0 + 20 + i * line_h, text=ln, anchor="w", fill=color,
                                 font=("DejaVu Sans Mono", -13, "bold" if i == 0 else "normal"), tags="help")
        self.tag_raise("help")

    def release_fast_blit(self) -> None:
        if self._blitter is not None:
            try:
                self._blitter.close()
            except Exception:
                pass
            self._blitter = None

    def set_overlay(self, line1: str | None, line2: str = "", stereo_split: bool = False) -> None:
        """Display a persistent live-settings HUD badge on top of video frames."""
        if not line1:
            self._overlay_lines = None
            self._overlay_last_key = None
            self._clear_overlay_items()
            return
        self._overlay_lines = (line1, line2)
        self._overlay_stereo = stereo_split
        self._draw_overlay()

    def _clear_overlay_items(self) -> None:
        for item in self._overlay_items:
            try:
                self.delete(item)
            except Exception:
                pass
        self._overlay_items.clear()

    def _raise_overlay(self) -> None:
        if not self._overlay_lines:
            return
        cw = max(1, self.winfo_width())
        ch = max(1, self.winfo_height())
        key = (self._overlay_lines, self._overlay_stereo, cw, ch)
        if self._overlay_items and self._overlay_last_key == key:
            for item in self._overlay_items:
                try:
                    self.tag_raise(item)
                except Exception:
                    pass
            return
        self._draw_overlay()

    def _draw_overlay(self) -> None:
        self._clear_overlay_items()
        if not self._overlay_lines:
            return
        cw = max(1, self.winfo_width())
        ch = max(1, self.winfo_height())
        if cw < 120 or ch < 80:
            return
        self._overlay_last_key = (self._overlay_lines, self._overlay_stereo, cw, ch)
        line1, line2 = self._overlay_lines
        box_h = 40 if line2 else 24
        if self._overlay_stereo:
            centers = (cw * 0.25, cw * 0.75)
            half_w = min(380, max(170, cw * 0.235))
            y0 = 12
            for cx in centers:
                bg = self.create_rectangle(
                    cx - half_w,
                    y0,
                    cx + half_w,
                    y0 + box_h,
                    fill="#0b101b",
                    outline="#38bdf8",
                    width=1,
                )
                t1 = self.create_text(
                    cx,
                    y0 + (12 if line2 else box_h // 2),
                    text=line1,
                    fill="#f8fafc",
                    font=("DejaVu Sans Mono", -11, "bold"),
                )
                self._overlay_items.extend([bg, t1])
                if line2:
                    t2 = self.create_text(
                        cx,
                        y0 + 28,
                        text=line2,
                        fill="#93c5fd",
                        font=("DejaVu Sans Mono", -10),
                    )
                    self._overlay_items.append(t2)
        else:
            x0, y0 = 10, 10
            max_chars = max(len(line1), len(line2))
            box_w = min(cw - 20, max(240, int(max_chars * 6.9) + 22))
            bg = self.create_rectangle(
                x0,
                y0,
                x0 + box_w,
                y0 + box_h,
                fill="#0b101b",
                outline="#38bdf8",
                width=1,
            )
            t1 = self.create_text(
                x0 + 10,
                y0 + (12 if line2 else box_h // 2),
                anchor="w",
                text=line1,
                fill="#f8fafc",
                font=("DejaVu Sans Mono", -11, "bold"),
            )
            self._overlay_items.extend([bg, t1])
            if line2:
                t2 = self.create_text(
                    x0 + 10,
                    y0 + 28,
                    anchor="w",
                    text=line2,
                    fill="#93c5fd",
                    font=("DejaVu Sans Mono", -10),
                )
                self._overlay_items.append(t2)

    def set_image(self, rgb_u8: np.ndarray | None) -> None:
        self._stereo_pair = None
        self._rgb = rgb_u8
        self._redraw()

    def set_stereo_eyes(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        aspect_mode: str = "fit",
        swap_eyes: bool = False,
    ) -> None:
        self._rgb = None
        self._stereo_pair = (left_rgb, right_rgb, aspect_mode, swap_eyes)
        self._redraw()

    def set_precomposed_image(self, rgb_u8: np.ndarray) -> None:
        """Blit a GPU-composed exact-canvas or active-height strip directly with zero CPU resize."""
        self._stereo_pair = None
        self._rgb = rgb_u8
        cw = max(1, self.winfo_width())
        ch = max(1, self.winfo_height())
        if cw < 10 or ch < 10:
            return
        ih, iw = rgb_u8.shape[:2]
        if iw != cw or ih > ch:
            self._redraw()
            return
        if self.fast_blit and self._fast_blit_rgb(rgb_u8, cw, ch):
            return
        pil_img = Image.fromarray(rgb_u8)
        if self._txt_item is not None:
            self.delete(self._txt_item)
            self._txt_item = None
        if self._photo is None or self._photo_wh != (iw, ih) or self._img_item is None:
            self._photo = ImageTk.PhotoImage(pil_img)
            self._photo_wh = (iw, ih)
            if self._img_item is None:
                self._img_item = self.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")
                self.tag_raise("help")
            else:
                self.coords(self._img_item, cw // 2, ch // 2)
                self.itemconfigure(self._img_item, image=self._photo)
        else:
            self._photo.paste(pil_img)
        if self._overlay_lines:
            self._raise_overlay()

    def _redraw(self) -> None:
        cw = max(1, self.winfo_width())
        ch = max(1, self.winfo_height())
        if cw < 10 or ch < 10:
            return

        if self._stereo_pair is not None:
            left_rgb, right_rgb, aspect_mode, swap_eyes = self._stereo_pair
            composed = compose_stereo_canvas(
                left_rgb,
                right_rgb,
                canvas_w=cw,
                canvas_h=ch,
                aspect_mode=aspect_mode,
                swap_eyes=swap_eyes,
            )
            self._photo = ImageTk.PhotoImage(Image.fromarray(composed))
            self._photo_wh = (cw, ch)
            if self._txt_item is not None:
                self.delete(self._txt_item)
                self._txt_item = None
            if self._img_item is None:
                self._img_item = self.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")
                self.tag_raise("help")
            else:
                self.coords(self._img_item, cw // 2, ch // 2)
                self.itemconfigure(self._img_item, image=self._photo)
            if self._overlay_lines:
                self._raise_overlay()
            return

        if self._rgb is None:
            self.delete("all")
            self._img_item = None
            self._overlay_items.clear()
            self._overlay_last_key = None
            self._txt_item = self.create_text(
                cw // 2,
                ch // 2,
                text=self._placeholder,
                fill="#7c8798",
                font=("DejaVu Sans", -14),
                justify="center",
            )
            if self._overlay_lines:
                self._draw_overlay()
            return

        ih, iw = self._rgb.shape[:2]
        scale = min(cw / float(iw), ch / float(ih))
        tw = max(1, int(round(iw * scale)))
        th = max(1, int(round(ih * scale)))

        pil_img = Image.fromarray(self._rgb).resize((tw, th), Image.Resampling.BILINEAR)
        if self._txt_item is not None:
            self.delete(self._txt_item)
            self._txt_item = None
        if self._photo is None or self._photo_wh != (tw, th) or self._img_item is None:
            self._photo = ImageTk.PhotoImage(pil_img)
            self._photo_wh = (tw, th)
            if self._img_item is None:
                self._img_item = self.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")
                self.tag_raise("help")
            else:
                self.coords(self._img_item, cw // 2, ch // 2)
                self.itemconfigure(self._img_item, image=self._photo)
        else:
            self._photo.paste(pil_img)
        if self._overlay_lines:
            self._raise_overlay()


class FullscreenPreviewWindow(tk.Toplevel):
    """Borderless fullscreen (no title bar) 3D preview & live playback window.

    Uses live canvas dimensions from window-manager <Configure> events so changing
    monitor resolution (e.g. 1920x1080 -> 3840x1080 or 3840x2160) while running
    always renders Left and Right eyes at their exact native aspect ratio without squishing.

    Hotkeys:
      - Up / Down: adjust 3D Stereo Strength (or Metric IPD) live (~49 ms cached re-warp)
      - [ / ]: adjust Pop-Out / Convergence live
      - P / Space: toggle live Depth Pro 2 streaming playback
      - A: cycle aspect mode (Fit 1:1 per Eye / Fill Each Half / Half-SBS)
      - V: cycle view (SBS / Anaglyph / Depth / Original)
      - T: toggle compact floating toolbar
      - Esc / F11 / Right-click: exit fullscreen
    """

    def __init__(
        self,
        parent: ctk.CTk,
        on_view_change: Callable[[str], None],
        on_step: Callable[[int], None],
        on_adjust_strength: Callable[[float], None],
        on_adjust_popout: Callable[[float], None],
        on_adjust_gamma: Callable[[float], None],
        on_adjust_maxdisp: Callable[[float], None],
        on_toggle_play: Callable[[], None],
        on_cycle_aspect: Callable[[], None],
        on_toggle_hud: Callable[[], None] = lambda: None,
        on_close: Callable[[], None] = lambda: None,
        on_toggle_raw: Callable[[], None] = lambda: None,
        on_set_size_tier: Callable[[int], None] = lambda _i: None,
        is_file_source: Callable[[], bool] = lambda: False,
    ):
        super().__init__(parent)
        self.title("Depth Pro 2 — 3D Live Theater — Fullscreen (Esc to Exit)")
        self.configure(background="#000000")
        self.minsize(480, 240)

        self.on_view_change = on_view_change
        self.on_step = on_step
        self.on_adjust_strength = on_adjust_strength
        self.on_adjust_popout = on_adjust_popout
        self.on_adjust_gamma = on_adjust_gamma
        self.on_adjust_maxdisp = on_adjust_maxdisp
        self.on_toggle_play = on_toggle_play
        self.on_cycle_aspect = on_cycle_aspect
        self.on_toggle_hud = on_toggle_hud
        self.on_toggle_raw = on_toggle_raw
        self.on_set_size_tier = on_set_size_tier
        self.is_file_source = is_file_source
        self.on_close_cb = on_close

        self._active = False
        self._fullscreen = False
        self._toolbar_visible = False
        self._hud_items: list[int] = []
        self._hud_timer_id: str | None = None
        self._passthrough_wid: int | None = None
        self._passthrough_title: str = ""
        self._target_focus_mode: bool = False
        self._override_mode: bool = False
        self._global_hotkeys: GlobalHotkeyListener | None = None
        self._last_mon_geom: tuple[int, int, int, int] | None = None
        self._parent_win = parent
        self._parent_hidden = False

        # Optional compact toolbar (hidden by default in borderless fullscreen; toggle with T)
        self.toolbar = ctk.CTkFrame(self, height=36, corner_radius=0, fg_color="#11161f")

        self.view_seg = ctk.CTkSegmentedButton(
            self.toolbar,
            values=["SBS", "Anaglyph", "Depth", "Original"],
            command=self._on_seg,
            height=24,
            font=("DejaVu Sans", 11),
        )
        self.view_seg.set(STATE.settings.preview_view)
        self.view_seg.pack(side="left", padx=8, pady=5)

        self.aspect_btn = ctk.CTkButton(
            self.toolbar,
            text=f"Aspect: {_aspect_label(STATE.settings.fullscreen_aspect)}",
            width=195,
            height=24,
            font=("DejaVu Sans", 11),
            fg_color="#2b3340",
            hover_color="#3b4759",
            command=self.on_cycle_aspect,
        )
        self.aspect_btn.pack(side="left", padx=4, pady=5)

        self.hud_btn = ctk.CTkButton(
            self.toolbar,
            text="HUD (I)",
            width=66,
            height=24,
            font=("DejaVu Sans", 10, "bold"),
            fg_color="#0284c7" if STATE.settings.show_live_hud else "#252c36",
            hover_color="#0369a1",
            command=self._on_hud_btn,
        )
        self.hud_btn.pack(side="left", padx=4, pady=5)

        self.focus_btn = ctk.CTkButton(
            self.toolbar,
            text="Focus: Target (F10)",
            width=136,
            height=24,
            font=("DejaVu Sans", 10, "bold"),
            fg_color="#0f766e",
            hover_color="#115e59",
            command=self.toggle_target_focus,
        )

        ctk.CTkButton(
            self.toolbar,
            text="Play/Pause (P)",
            width=105,
            height=24,
            font=("DejaVu Sans", 11),
            fg_color="#16a34a",
            hover_color="#15803d",
            command=self.on_toggle_play,
        ).pack(side="left", padx=4, pady=5)

        ctk.CTkButton(
            self.toolbar,
            text="Exit Fullscreen (F11/Esc)",
            width=155,
            height=24,
            font=("DejaVu Sans", 11),
            fg_color="#b91c1c",
            hover_color="#991b1b",
            command=self.close_fullscreen,
        ).pack(side="right", padx=8, pady=5)

        self.canvas = AspectImageCanvas(
            self,
            placeholder="Borderless Fullscreen 3D Preview\nQ-Y Size | U Raw | I Info HUD | ↑/↓ Depth | [/] Pop-Out | P/Space Play | A Aspect | Esc Exit",
            background="#000000",
            highlightthickness=0,
            bd=0,
            takefocus=1,
        )
        self.canvas.pack(fill="both", expand=True)

        # Bind all controls on BOTH Toplevel and Canvas so X11/Mutter focus never drops keys
        for widget in (self, self.canvas):
            widget.bind("<Escape>", lambda _e: self._handle_key(self.close_fullscreen))
            widget.bind("<F11>", lambda _e: self._handle_key(self.close_fullscreen))
            widget.bind("<Up>", lambda _e: self._handle_key(lambda: self.on_adjust_strength(0.2)))
            widget.bind("<Down>", lambda _e: self._handle_key(lambda: self.on_adjust_strength(-0.2)))
            widget.bind("<bracketright>", lambda _e: self._handle_key(lambda: self.on_adjust_popout(0.05)))
            widget.bind("<bracketleft>", lambda _e: self._handle_key(lambda: self.on_adjust_popout(-0.05)))
            widget.bind("<comma>", lambda _e: self._handle_key(lambda: self.on_adjust_gamma(-0.05)))
            widget.bind("<period>", lambda _e: self._handle_key(lambda: self.on_adjust_gamma(0.05)))
            widget.bind("<less>", lambda _e: self._handle_key(lambda: self.on_adjust_gamma(-0.05)))
            widget.bind("<greater>", lambda _e: self._handle_key(lambda: self.on_adjust_gamma(0.05)))
            widget.bind("<minus>", lambda _e: self._handle_key(lambda: self.on_adjust_maxdisp(-0.2)))
            widget.bind("<equal>", lambda _e: self._handle_key(lambda: self.on_adjust_maxdisp(0.2)))
            widget.bind("<plus>", lambda _e: self._handle_key(lambda: self.on_adjust_maxdisp(0.2)))
            widget.bind("<KP_Subtract>", lambda _e: self._handle_key(lambda: self.on_adjust_maxdisp(-0.2)))
            widget.bind("<KP_Add>", lambda _e: self._handle_key(lambda: self.on_adjust_maxdisp(0.2)))
            widget.bind("<KeyPress-p>", lambda _e: self._handle_key(self.on_toggle_play))
            widget.bind("<KeyPress-P>", lambda _e: self._handle_key(self.on_toggle_play))
            widget.bind("<space>", lambda _e: self._handle_key(self.on_toggle_play))
            widget.bind("<KeyPress-a>", lambda _e: self._handle_key(self.on_cycle_aspect))
            widget.bind("<KeyPress-A>", lambda _e: self._handle_key(self.on_cycle_aspect))
            widget.bind("<KeyPress-v>", lambda _e: self._handle_key(self._cycle_view))
            widget.bind("<KeyPress-V>", lambda _e: self._handle_key(self._cycle_view))
            widget.bind("<KeyPress-i>", lambda _e: self._handle_key(self.on_toggle_hud))
            widget.bind("<KeyPress-I>", lambda _e: self._handle_key(self.on_toggle_hud))
            widget.bind("<KeyPress-h>", lambda _e: self._handle_key(self.toggle_help))
            widget.bind("<KeyPress-H>", lambda _e: self._handle_key(self.toggle_help))
            widget.bind("<KeyPress-u>", lambda _e: self._handle_key(self.on_toggle_raw))
            widget.bind("<KeyPress-U>", lambda _e: self._handle_key(self.on_toggle_raw))
            for ti, key in enumerate("qwerty"):
                widget.bind(f"<KeyPress-{key}>", lambda _e, i=ti: self._handle_key(lambda: self.on_set_size_tier(i)))
                widget.bind(f"<KeyPress-{key.upper()}>", lambda _e, i=ti: self._handle_key(lambda: self.on_set_size_tier(i)))
            widget.bind("<F7>", lambda _e: self._handle_key(self.toggle_cuda_graph))
            widget.bind("<F8>", lambda _e: self._handle_key(self.toggle_fast_grab))
            widget.bind("<F9>", lambda _e: self._handle_key(self.toggle_fast_display))

        self.canvas.bind("<Button-1>", lambda _e: self._on_canvas_click())

        self.protocol("WM_DELETE_WINDOW", self.close_fullscreen)
        self.withdraw()

    def _handle_key(self, fn: Callable[[], None]) -> str:
        fn()
        return "break"

    def _fast_status(self) -> str:
        return (
            f"CUDA graphs (F7): {'ON' if LIVE_CUDA_GRAPH.enabled else 'off'}   |   "
            f"Fast grab (F8): {'ON' if FAST_GRAB.enabled else 'off'}   |   "
            f"Fast display (F9): {'ON' if self.canvas.fast_blit else 'off'}"
        )

    def toggle_cuda_graph(self) -> None:
        LIVE_CUDA_GRAPH.enabled = not LIVE_CUDA_GRAPH.enabled
        self.flash_hud(self._fast_status(), duration_ms=2500)

    def toggle_fast_grab(self) -> None:
        FAST_GRAB.enabled = not FAST_GRAB.enabled
        self.flash_hud(self._fast_status(), duration_ms=2500)

    def toggle_fast_display(self) -> None:
        self.canvas.fast_blit = not self.canvas.fast_blit
        if not self.canvas.fast_blit:
            self.canvas.release_fast_blit()
        self.flash_hud(self._fast_status(), duration_ms=2500)

    def _on_canvas_click(self) -> None:
        if self._passthrough_wid is not None and self._target_focus_mode:
            self._apply_target_focus()
        else:
            self._claim_focus()

    def _claim_focus(self) -> None:
        if self._active:
            try:
                self.lift()
                if self._override_mode:
                    self.canvas.focus_set()
                    self.update_idletasks()
                    if not focus_overlay_window(int(self.winfo_id())):
                        self.focus_force()
                        self.canvas.focus_set()
                else:
                    self.focus_force()
                    self.canvas.focus_set()
            except Exception:
                pass

    def _restore_active_focus(self) -> None:
        """Keep keyboard focus on whichever target is active (captured window vs SBS controls)."""
        if not self._active:
            return
        if self._passthrough_wid is not None and self._target_focus_mode:
            self._apply_target_focus()
        else:
            self._claim_focus()

    def _sync_focus_btn(self) -> None:
        if self._passthrough_wid is None:
            try:
                self.focus_btn.pack_forget()
            except Exception:
                pass
            return
        try:
            if not self.focus_btn.winfo_ismapped():
                self.focus_btn.pack(side="left", padx=4, pady=5, after=self.hud_btn)
        except Exception:
            pass
        if self._target_focus_mode:
            self.focus_btn.configure(text="Focus: Target (F10)", fg_color="#0f766e", hover_color="#115e59")
        else:
            self.focus_btn.configure(text="Focus: SBS (F10)", fg_color="#2563eb", hover_color="#1d4ed8")

    def _apply_target_focus(self) -> None:
        if not self._active or self._passthrough_wid is None:
            return
        try:
            o_wid = int(self.winfo_id())
        except Exception:
            o_wid = None
        focus_window_under_overlay(self._passthrough_wid, o_wid)
        if o_wid:
            self.after(60, lambda w=o_wid: raise_window_no_focus(w) if (self._active and self._override_mode) else None)
            self.after(180, lambda w=o_wid: raise_window_no_focus(w) if (self._active and self._override_mode) else None)

    def toggle_target_focus(self) -> None:
        """Toggle keyboard focus live between the captured floating window/game and SBS controls."""
        if not self._active or self._passthrough_wid is None:
            return
        self._target_focus_mode = not self._target_focus_mode
        self._sync_focus_btn()
        short_t = (self._passthrough_title or "Window")[:24]
        if self._target_focus_mode:
            self._apply_target_focus()
            self.flash_hud(
                f"Keys -> {short_t}  |  3D shortcuts paused: press F10 to get them back",
                duration_ms=2600,
            )
        else:
            self._claim_focus()
            self.flash_hud(
                f"3D shortcuts active  |  H: list  |  Esc: Exit  |  F10: Keys to {short_t}",
                duration_ms=2600,
            )

    def _stop_global_hotkeys(self) -> None:
        if self._global_hotkeys is not None:
            try:
                self._global_hotkeys.stop()
            except Exception:
                pass
            self._global_hotkeys = None

    def _sync_overlay_monitor_size(self) -> None:
        """Event-driven resize when X11 RandR reports a monitor resolution change (0 polling)."""
        if not self._active or not self._override_mode:
            return
        try:
            cx = self.winfo_rootx() + max(1, self.winfo_width()) // 2
            cy = self.winfo_rooty() + max(1, self.winfo_height()) // 2
            geom = get_monitor_geometry_for_point(cx, cy)
            if geom is not None and geom != self._last_mon_geom:
                self._last_mon_geom = geom
                mx, my, mw, mh = geom
                self.geometry(f"{mw}x{mh}+{mx}+{my}")
                self.update_idletasks()
                raise_window_no_focus(int(self.winfo_id()))
        except Exception:
            pass

    @property
    def active(self) -> bool:
        return self._active

    def _on_seg(self, choice: str) -> None:
        self.on_view_change(choice)
        self._restore_active_focus()

    def _cycle_view(self) -> None:
        order = ["SBS", "Anaglyph", "Depth", "Original"]
        cur = STATE.settings.preview_view
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "SBS"
        self.on_view_change(nxt)
        self.flash_hud(f"View: {nxt}  |  A: Aspect  |  Esc: Exit")

    def _on_hud_btn(self) -> None:
        self.on_toggle_hud()
        self._restore_active_focus()

    def sync_hud_button(self, enabled: bool) -> None:
        self.hud_btn.configure(fg_color="#0284c7" if enabled else "#252c36")

    def set_live_overlay(self, line1: str | None, line2: str = "") -> None:
        stereo = STATE.settings.preview_view == "SBS"
        self.canvas.set_overlay(line1, line2, stereo_split=stereo)

    def sync_view_selector(self, choice: str) -> None:
        if self.view_seg.get() != choice:
            self.view_seg.set(choice)

    def sync_aspect_label(self, mode: str) -> None:
        self.aspect_btn.configure(text=f"Aspect: {_aspect_label(mode)}")

    def _help_lines(self) -> list[str]:
        lines = [
            "KEYBOARD SHORTCUTS        H: show / hide this list",
            "Esc / F11     Exit fullscreen",
            "Up / Down     3D strength",
            "[  /  ]       Pop-out (convergence)",
            ",  /  .       Depth curve (gamma)",
            "-  /  =       Max disparity cap",
            "Q W E R T Y   Live depth size (384 - 960 px)",
            "A             Aspect: Fit / Fill / Half-SBS",
            "V             View: SBS / Anaglyph / Depth / Original",
            "I             Live info HUD",
        ]
        if self.is_file_source():
            lines.append("P / Space     Play / pause")
        if self._passthrough_wid is not None:
            lines += [
                "F10           Send keys to the streamed window",
                "NOTE: after F10 these shortcuts go to that window.",
                "NOTE: press F10 again to use them here.",
            ]
        return lines

    def show_help(self, duration_ms: int | None = 10000) -> None:
        if not self._active:
            return
        until = None if duration_ms is None else time.perf_counter() + duration_ms / 1000.0
        self.canvas.set_help(self._help_lines(), until)
        if duration_ms is not None:
            self.after(duration_ms + 50, lambda: self.canvas._draw_help_tk())

    def hide_help(self) -> None:
        self.canvas.set_help(None)

    def toggle_help(self) -> None:
        if self.canvas.help_visible():
            self.hide_help()
        else:
            self.show_help(None)

    def toggle_toolbar(self) -> None:
        if self._toolbar_visible:
            self.toolbar.pack_forget()
            self._toolbar_visible = False
        else:
            self.toolbar.pack(fill="x", side="top", before=self.canvas)
            self._toolbar_visible = True
        self._restore_active_focus()

    def open_fullscreen(
        self,
        passthrough_wid: int | None = None,
        passthrough_title: str = "",
    ) -> None:
        """Open true borderless fullscreen (no title bar, no toolbar) adapting to live resolution.

        When ``passthrough_wid`` is given (Live Fullscreen on a captured floating window or game),
        maps as an X11 ``override_redirect`` fullscreen overlay so it stays visually above
        everything while giving true keyboard focus to the captured target window (for play/pause,
        seek, or playing games). ``Esc`` / ``F11`` exits fullscreen; ``F10`` toggles keyboard
        focus between the target window and SBS controls.
        """
        self._stop_global_hotkeys()
        if self._toolbar_visible:
            self.toolbar.pack_forget()
            self._toolbar_visible = False

        self._passthrough_wid = int(passthrough_wid) if passthrough_wid else None
        self._passthrough_title = str(passthrough_title or "")
        # Keep keyboard focus on the SBS overlay so Esc always exits; F10 hands focus to the window.
        self._target_focus_mode = False
        self._sync_focus_btn()

        self._active = True
        self._fullscreen = True

        if self._passthrough_wid is not None:
            # Resolve live monitor geometry where the main SBS window currently sits
            try:
                px = self._parent_win.winfo_rootx() + max(1, self._parent_win.winfo_width()) // 2
                py = self._parent_win.winfo_rooty() + max(1, self._parent_win.winfo_height()) // 2
            except Exception:
                px, py = 0, 0
            geom = get_monitor_geometry_for_point(px, py)
            if geom is None:
                geom = (0, 0, max(640, self.winfo_screenwidth()), max(360, self.winfo_screenheight()))
            self._last_mon_geom = geom
            mx, my, mw, mh = geom

            self.withdraw()
            try:
                self.attributes("-fullscreen", False)
                self.attributes("-topmost", False)
            except Exception:
                pass
            self._override_mode = True
            self.overrideredirect(True)
            if sys.platform == "win32":
                try:
                    self.attributes("-topmost", True)
                except Exception:
                    pass
            self.geometry(f"{mw}x{mh}+{mx}+{my}")
            self.deiconify()
            self.update_idletasks()

            # Register event-driven global hotkeys + RandR screen-change listener (zero polling!)
            self._global_hotkeys = GlobalHotkeyListener(
                on_f11=lambda: self.after(0, self.close_fullscreen),
                on_f10=lambda: self.after(0, self.toggle_target_focus),
                on_screen_change=lambda: self.after(120, self._sync_overlay_monitor_size),
                on_f8=lambda: self.after(0, self.toggle_fast_grab),
                on_f9=lambda: self.after(0, self.toggle_fast_display),
                on_f7=lambda: self.after(0, self.toggle_cuda_graph),
            )

            # Keep focus on our 3D overlay (Esc exits); F10 gives keys to the captured window.
            self._claim_focus()
            self.after(140, lambda: self._claim_focus() if (self._active and not self._target_focus_mode) else None)
            short_t = (self._passthrough_title or "Window")[:24]
            self.after(
                180,
                lambda t=short_t: self.flash_hud(
                    f"H: keyboard shortcuts  |  Esc: Exit  |  F10: Send keys to {t}",
                    duration_ms=3600,
                ),
            )
            self.after(250, self._hide_parent)
            self.after(300, self.show_help)
            return

        # Standard WM-managed borderless fullscreen (Video File / Camera preview)
        if self._override_mode:
            self.withdraw()
            self.overrideredirect(False)
            self._override_mode = False
        self.deiconify()
        # Do NOT pin stale startup winfo_screenwidth() geometry — let Mutter stretch
        # borderless fullscreen to the true current monitor resolution (e.g. 3840x2160).
        self.attributes("-topmost", True)
        self.attributes("-fullscreen", True)
        self.update_idletasks()
        self._claim_focus()
        self.after(80, self._claim_focus)
        self.after(
            140,
            lambda: self.flash_hud("H: keyboard shortcuts  |  Esc: Exit", duration_ms=2800),
        )
        self.after(250, self._hide_parent)
        self.after(300, self.show_help)

    def _hide_parent(self) -> None:
        """Withdraw the main control window while fullscreen is up so it costs no redraw/compositing."""
        if not self._active or self._parent_hidden:
            return
        try:
            self._parent_win.withdraw()
            self._parent_hidden = True
        except Exception:
            pass

    def _show_parent(self) -> None:
        if not self._parent_hidden:
            return
        self._parent_hidden = False
        try:
            self._parent_win.deiconify()
        except Exception:
            pass

    def close_fullscreen(self) -> None:
        if not self._active:
            return
        self._active = False
        self._fullscreen = False
        self._target_focus_mode = False
        self._passthrough_wid = None
        self._passthrough_title = ""
        self._last_mon_geom = None
        self._stop_global_hotkeys()
        self._clear_hud()
        self.hide_help()
        self._sync_focus_btn()
        self.withdraw()
        if self._override_mode:
            try:
                self.overrideredirect(False)
            except Exception:
                pass
            self._override_mode = False
        try:
            self.attributes("-fullscreen", False)
            self.attributes("-topmost", False)
        except Exception:
            pass
        self.canvas.release_fast_blit()
        self._show_parent()
        self.on_close_cb()

    def show_stereo_eyes(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        aspect_mode: str = "fit",
        swap_eyes: bool = False,
    ) -> None:
        if self._active:
            self.canvas.set_stereo_eyes(left_rgb, right_rgb, aspect_mode=aspect_mode, swap_eyes=swap_eyes)

    def show_single_image(self, rgb_u8: np.ndarray | None) -> None:
        if self._active:
            self.canvas.set_image(rgb_u8)

    def show_precomposed_frame(self, rgb_u8: np.ndarray) -> None:
        if self._active:
            self.canvas.set_precomposed_image(rgb_u8)

    def canvas_size(self) -> tuple[int, int]:
        cw = max(160, int(self.canvas.winfo_width()))
        ch = max(90, int(self.canvas.winfo_height()))
        return cw, ch

    def flash_hud(self, text: str, duration_ms: int = 1800) -> None:
        """Draw a symmetric stereo HUD toast (duplicated on L/R halves in SBS so both eyes fuse cleanly)."""
        self._clear_hud()
        if not self._active:
            return
        # Fast display draws over Tk items, so also stamp the toast into the frames.
        self.canvas._fast_label = (text, time.perf_counter() + duration_ms / 1000.0)
        cw = max(320, self.canvas.winfo_width())
        ch = max(200, self.canvas.winfo_height())
        y = ch - 34
        is_sbs = STATE.settings.preview_view == "SBS"
        centers = (cw * 0.25, cw * 0.75) if is_sbs else (cw * 0.5,)
        half_box = min(360, max(160, cw * (0.23 if is_sbs else 0.42)))
        for cx in centers:
            bg = self.canvas.create_rectangle(
                cx - half_box, y - 14, cx + half_box, y + 14, fill="#0b0f17", outline="#334155"
            )
            txt = self.canvas.create_text(
                cx,
                y,
                text=text,
                fill="#e2e8f0",
                font=("DejaVu Sans", -12, "bold"),
            )
            self._hud_items.extend([bg, txt])

        if self._hud_timer_id is not None:
            try:
                self.after_cancel(self._hud_timer_id)
            except Exception:
                pass
        self._hud_timer_id = self.after(duration_ms, self._clear_hud)

    def _clear_hud(self) -> None:
        self._hud_timer_id = None
        for item in self._hud_items:
            try:
                self.canvas.delete(item)
            except Exception:
                pass
        self._hud_items.clear()


class DepthPro2SBSApp:
    """Main standalone Tkinter/CustomTkinter desktop studio."""

    def __init__(self) -> None:
        ctk.set_appearance_mode("dark")
        if THEME_PATH.exists():
            ctk.set_default_color_theme(str(THEME_PATH))

        self.root = ctk.CTk(className="DepthPro2SBS")
        self.root.title("Depth Pro 2 — 3D Live Theater — by Riven Phoenix (www.AlienThink.com)")
        self.root.geometry("440x900")
        self.root.minsize(420, 600)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        icon_path = APP_DIR / "icon.png"  # portable build
        if not icon_path.exists():
            icon_path = APP_DIR / "appimage" / "DepthPro2SBS.AppDir" / "depthpro2-sbs.png"
        if icon_path.exists():
            try:
                self._app_icon = ImageTk.PhotoImage(Image.open(icon_path))
                self.root.iconphoto(True, self._app_icon)
            except Exception:
                pass

        # Thread-safe UI event queue + latest-frame mailboxes
        self._closing: bool = False
        self._model_loading: bool = False
        self._preview_busy: bool = False
        self._preview_thread: threading.Thread | None = None
        self._download_cancel = threading.Event()
        self._ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._latest_live_frame: np.ndarray | None = None
        self._live_frame_lock = threading.Lock()

        # Single-frame Depth Pro 2 cache so adjusting stereo sliders re-warps in ~49 ms!
        self._depth_cache_key: tuple | None = None
        self._depth_cache_data: tuple | None = None  # (rgb_u8, inv_depth, depth, f_px_native, actual_t, infer_wh)
        self._stereo_debounce_id: str | None = None
        self._preview_req_id: int = 0

        # Live Depth Pro 2 streaming playback state (video file OR live captured window/webcam)
        self._live_play_stop = threading.Event()
        self._live_playing: bool = False
        self._live_source_mode: str = "window"  # "window" | "file"
        self._live_sources_map: dict[str, CaptureSource] = {}
        self._active_window_src: CaptureSource | None = None
        self._live_canvas_size: tuple[int, int] = (1920, 1080)
        self._live_audio_proc: subprocess.Popen | None = None
        self._latest_stream_payload = None
        self._stream_lock = threading.Lock()
        self._last_live_fps: float = 0.0
        self._last_live_infer_wh: tuple[int, int] | None = None
        self._last_live_model_name: str = STATE.settings.model_name
        self._last_vram_poll_t: float = 0.0
        self._live_switching_msg: str | None = None

        self.fs_window = FullscreenPreviewWindow(
            self.root,
            on_view_change=self._set_preview_view,
            on_step=self._on_fullscreen_step,
            on_adjust_strength=self._on_adjust_strength,
            on_adjust_popout=self._on_adjust_popout,
            on_adjust_gamma=self._on_adjust_gamma,
            on_adjust_maxdisp=self._on_adjust_maxdisp,
            on_toggle_play=self._on_toggle_live_play,
            on_cycle_aspect=self._on_cycle_aspect,
            on_toggle_hud=self._toggle_live_hud,
            on_close=self._on_fullscreen_close,
            on_toggle_raw=self._toggle_live_raw,
            on_set_size_tier=self._set_live_size_tier,
            is_file_source=lambda: self._live_source_mode == "file",
        )

        self._build_layout()
        self._bind_hotkeys()
        self._refresh_saved_outputs()
        self._refresh_live_sources()
        self._sync_preset_ui()


        # Start 40ms UI event loop poller
        self.root.after(40, self._poll_ui_queue)
        # First launch: offer to download the model so everything works without hunting for a button
        self.root.after(900, self._offer_first_model_download)

    def _offer_first_model_download(self) -> None:
        if self._closing or is_model_downloaded(MODEL_NAME):
            return
        if messagebox.askyesno(
            "Depth Pro 2 — 3D Live Theater: First Launch",
            "The Depth Pro 2 H depth model (about 3.4 GB) needs to be downloaded once.\n\n"
            "Download it now? You can watch the progress at the bottom of section 1.\n\n"
            "(If you choose No, use 'Download Model' in section 3 later.)",
        ):
            self._download_all_models_async()

    # ------------------------------------------------------------------
    # Layout construction
    # ------------------------------------------------------------------

    def _hardware_status_text(self) -> str:
        ff = "FFmpeg OK" if find_tool("ffmpeg") else "FFmpeg MISSING"
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            vram = p.total_memory / (1024**3)
            gpu = f"{p.name} ({vram:.1f} GB)"
        elif torch.backends.mps.is_available():
            gpu = "Apple MPS"
        else:
            gpu = "CPU only"
        return f"{gpu}  ·  {ff}"

    def _build_layout(self) -> None:
        # ---- Top Header (sized for the single narrow column) ----
        header = ctk.CTkFrame(self.root, corner_radius=0, fg_color="#11161f")
        header.pack(fill="x", side="top")

        ctk.CTkLabel(
            header,
            text="Depth Pro 2 — 3D Live Theater",
            font=("DejaVu Sans", 15, "bold"),
            text_color="#f8fafc",
            anchor="w",
        ).pack(fill="x", padx=14, pady=(6, 0))
        credit = ctk.CTkLabel(
            header,
            text="by Riven Phoenix  ·  www.AlienThink.com",
            font=ctk.CTkFont(family="DejaVu Sans", size=13, weight="bold", underline=True),
            text_color="#60a5fa",
            anchor="w",
            cursor="hand2",
        )
        credit.pack(fill="x", padx=14, pady=(0, 2))
        credit.bind("<Button-1>", lambda _e: webbrowser.open("https://www.alienthink.com"))
        sub_row = ctk.CTkFrame(header, fg_color="transparent")
        sub_row.pack(fill="x", padx=14, pady=(0, 6))
        ctk.CTkLabel(
            sub_row,
            text=self._hardware_status_text(),
            font=("DejaVu Sans", 10),
            text_color="#94a3b8",
            anchor="w",
        ).pack(side="left")
        ctk.CTkButton(
            sub_row,
            text="Outputs Folder",
            width=110,
            height=24,
            font=("DejaVu Sans", 10),
            fg_color="#334155",
            hover_color="#475569",
            command=lambda: _open_with_system(OUTPUT_DIR),
        ).pack(side="right")

        # ---- Main Two-Pane Container ----
        body = ctk.CTkFrame(self.root, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=10, pady=(8, 10))
        body.grid_columnconfigure(0, weight=1, minsize=395)
        body.grid_rowconfigure(0, weight=1)

        # Left scrollable control sidebar
        self.sidebar = ctk.CTkScrollableFrame(body, width=385, fg_color="transparent")
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        # Former right workspace (preview canvas, timeline, quality bar). It is still built because
        # many handlers update its widgets, but it is never shown. Render controls live in the sidebar.
        self.workspace = ctk.CTkFrame(body, fg_color="transparent")
        self.workspace.grid_rowconfigure(2, weight=1)
        self.workspace.grid_columnconfigure(0, weight=1)

        self._build_sidebar()
        self._build_workspace()

    def _section_card(self, parent, title: str) -> ctk.CTkFrame:
        card = ctk.CTkFrame(parent, border_width=1, border_color="#2a313d")
        card.pack(fill="x", pady=(0, 8), padx=2)
        hdr = ctk.CTkLabel(
            card,
            text=title,
            font=("DejaVu Sans", 12, "bold"),
            text_color="#93c5fd",
            anchor="w",
        )
        hdr.pack(fill="x", padx=10, pady=(7, 4))
        return card

    def _add_labeled_menu(
        self,
        parent,
        label: str,
        values: list[str],
        initial: str,
        command: Callable[[str], None],
    ) -> ctk.CTkOptionMenu:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=3)
        ctk.CTkLabel(row, text=label, width=132, anchor="w", font=("DejaVu Sans", 11)).pack(side="left")
        menu = ctk.CTkOptionMenu(row, values=values, command=command, height=26, font=("DejaVu Sans", 11))
        menu.set(initial)
        menu.pack(side="right", fill="x", expand=True)
        return menu

    def _add_labeled_slider(
        self,
        parent,
        label: str,
        from_: float,
        to: float,
        initial: float,
        fmt: str,
        on_change: Callable[[float], None],
        steps: int | None = None,
        default: float | None = None,
    ) -> tuple[ctk.CTkFrame, ctk.CTkSlider, ctk.CTkLabel]:
        default_val = initial if default is None else float(default)
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.pack(fill="x", padx=10, pady=(3, 4))
        top = ctk.CTkFrame(box, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkLabel(top, text=label, anchor="w", font=("DejaVu Sans", 11)).pack(side="left")

        reset_btn = ctk.CTkButton(
            top,
            text="\u21ba",
            width=22,
            height=20,
            corner_radius=4,
            font=("DejaVu Sans", 12, "bold"),
            fg_color="#252c36",
            hover_color="#3b4759",
            text_color="#64748b",
        )
        reset_btn.pack(side="right", padx=(6, 0))

        val_lbl = ctk.CTkLabel(
            top,
            text=fmt.format(initial),
            anchor="e",
            font=("DejaVu Sans Mono", 11),
            text_color="#60a5fa",
        )
        val_lbl.pack(side="right")

        def _update_reset_style(v: float) -> None:
            is_default = abs(float(v) - default_val) < 1e-4
            if is_default:
                reset_btn.configure(fg_color="#252c36", text_color="#64748b")
            else:
                reset_btn.configure(fg_color="#1f538d", text_color="#f8fafc")

        def _cb(v: float) -> None:
            val_lbl.configure(text=fmt.format(v))
            _update_reset_style(v)
            on_change(v)

        kwargs = dict(from_=from_, to=to, command=_cb, height=16)
        if steps is not None:
            kwargs["number_of_steps"] = steps
        slider = ctk.CTkSlider(box, **kwargs)
        slider.set(initial)
        slider.pack(fill="x", pady=(2, 0))

        def _reset() -> None:
            slider.set(default_val)
            _cb(default_val)

        def _set_val_ui(v: float) -> None:
            slider.set(v)
            val_lbl.configure(text=fmt.format(v))
            _update_reset_style(v)

        reset_btn.configure(command=_reset)
        _update_reset_style(initial)
        slider._reset_fn = _reset  # type: ignore[attr-defined]
        slider._set_val_ui = _set_val_ui  # type: ignore[attr-defined]
        return box, slider, val_lbl

    def _build_sidebar(self) -> None:
        s = STATE.settings
        d = AppSettings()

        # ---- Card 1: Live 3D Source (Window / Cam picker, then Video File picker) ----
        c_live = self._section_card(self.sidebar, "1. Live 3D Source")

        mode_bar = ctk.CTkFrame(c_live, fg_color="transparent")
        mode_bar.pack(fill="x", padx=10, pady=(2, 4))
        ctk.CTkLabel(mode_bar, text="Source", width=74, anchor="w", font=("DejaVu Sans", 11)).pack(side="left")
        self.live_mode_seg = ctk.CTkSegmentedButton(
            mode_bar,
            values=["Video File", "Window / Cam"],
            command=self._on_live_mode_change,
            height=24,
            font=("DejaVu Sans", 11, "bold"),
        )
        self.live_mode_seg.set("Window / Cam")
        self.live_mode_seg.pack(side="right", fill="x", expand=True)

        win_row = ctk.CTkFrame(c_live, fg_color="transparent")
        win_row.pack(fill="x", padx=10, pady=(2, 4))
        self._win_row = win_row
        win_row.grid_columnconfigure(0, weight=1)
        win_row.grid_columnconfigure(1, weight=0)
        self.live_src_var = ctk.StringVar(value="(no windows found)")
        self.live_src_menu = ctk.CTkOptionMenu(
            win_row,
            variable=self.live_src_var,
            values=["(no windows found)"],
            command=self._on_live_window_selected,
            width=180,
            height=26,
            dynamic_resizing=False,
            font=("DejaVu Sans", 11),
        )
        self.live_src_menu.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.live_refresh_btn = ctk.CTkButton(
            win_row,
            text="\u21bb Refresh",
            width=74,
            height=26,
            font=("DejaVu Sans", 11, "bold"),
            fg_color="#334155",
            hover_color="#475569",
            command=self._refresh_live_sources,
        )
        self.live_refresh_btn.grid(row=0, column=1, sticky="e")

        # Video file picker (enabled only when Source = Video File)
        file_box = ctk.CTkFrame(c_live, fg_color="transparent")
        file_box.pack(fill="x", padx=10, pady=(2, 4))
        self._src_card = file_box
        btn_row = ctk.CTkFrame(file_box, fg_color="transparent")
        btn_row.pack(fill="x")
        ctk.CTkButton(
            btn_row,
            text="Select Video...",
            height=26,
            command=self._choose_video_dialog,
        ).pack(fill="x", expand=True)
        self.video_info_lbl = ctk.CTkLabel(
            file_box,
            text="No video selected",
            justify="left",
            anchor="w",
            font=("DejaVu Sans Mono", 10),
            text_color="#cbd5e1",
            wraplength=345,
        )
        self.video_info_lbl.pack(fill="x", pady=(3, 0))

        self.live_depth_menu = self._add_labeled_menu(
            c_live,
            "Live Depth Size",
            [lbl for lbl, _ in LIVE_DEPTH_MAP],
            _label_for(LIVE_DEPTH_MAP, s.live_depth_dim),
            self._on_live_depth_change,
        )

        # Compact 1-row crop margins (handy for trimming browser tabs/bars; 0% for Picture-in-Picture)
        crop_row = ctk.CTkFrame(c_live, fg_color="transparent")
        crop_row.pack(fill="x", padx=10, pady=(3, 4))
        ctk.CTkLabel(crop_row, text="Crop", width=36, anchor="w", font=("DejaVu Sans", 10), text_color="#94a3b8").pack(side="left")
        for short_lbl, attr in (("T", "crop_top_pct"), ("B", "crop_bottom_pct"), ("L", "crop_left_pct"), ("R", "crop_right_pct")):
            ctk.CTkLabel(crop_row, text=short_lbl, width=12, font=("DejaVu Sans", 10), text_color="#cbd5e1").pack(side="left", padx=(3, 1))
            init_pct = f"{int(round(getattr(s, attr)))}%"
            if init_pct not in CROP_PCT_VALUES:
                init_pct = "0%"
            m = ctk.CTkOptionMenu(
                crop_row,
                values=CROP_PCT_VALUES,
                width=58,
                height=22,
                font=("DejaVu Sans", 10),
                command=lambda val, a=attr: setattr(STATE.settings, a, float(val.rstrip("%"))),
            )
            m.set(init_pct)
            m.pack(side="left", padx=(0, 2))

        live_btn_row = ctk.CTkFrame(c_live, fg_color="transparent")
        live_btn_row.pack(fill="x", padx=10, pady=(4, 8))
        # Single live button: always opens borderless fullscreen (Esc exits).
        self.live_win_btn = ctk.CTkButton(
            live_btn_row,
            text=LIVE_BTN_IDLE_TEXT,
            height=30,
            font=("DejaVu Sans", 11, "bold"),
            fg_color="#0f766e",
            hover_color="#115e59",
            command=lambda: self._toggle_live_sbs(fullscreen=True),
        )
        self.live_win_btn.pack(fill="x", expand=True)

        # Video-file render controls (built in _build_workspace; enabled only when Source = Video File)
        self._render_box = ctk.CTkFrame(c_live, fg_color="transparent")
        self._render_box.pack(fill="x", padx=10, pady=(0, 8))

        self._apply_live_mode_ui()

        # ---- Card 2: 3D Stereo & VR Glasses ----
        c_sbs = self._section_card(self.sidebar, "2. 3D Stereo & VR Glasses")

        self.format_menu = self._add_labeled_menu(
            c_sbs,
            "Output 3D Format",
            [lbl for lbl, _ in FORMAT_MAP],
            _label_for(FORMAT_MAP, s.sbs_format),
            self._on_format_change,
        )

        # Depth scaling mode toggle
        mode_row = ctk.CTkFrame(c_sbs, fg_color="transparent")
        mode_row.pack(fill="x", padx=10, pady=4)
        ctk.CTkLabel(mode_row, text="Depth Scaling", width=132, anchor="w", font=("DejaVu Sans", 11)).pack(side="left")
        self.depth_mode_seg = ctk.CTkSegmentedButton(
            mode_row,
            values=["Adaptive", "Metric IPD"],
            command=self._on_depth_mode_change,
            height=24,
            font=("DejaVu Sans", 11),
        )
        self.depth_mode_seg.set("Metric IPD" if s.depth_mode == "metric" else "Adaptive")
        self.depth_mode_seg.pack(side="right", fill="x", expand=True)

        self.strength_box, self.strength_slider, _ = self._add_labeled_slider(
            c_sbs,
            "3D Stereo Strength (% width)",
            0.5,
            6.0,
            s.stereo_strength_pct,
            "{:.1f}%",
            self._on_strength_change,
            steps=55,
            default=d.stereo_strength_pct,
        )
        self.ipd_box, self.ipd_slider, _ = self._add_labeled_slider(
            c_sbs,
            "Virtual Eye Separation / IPD",
            15.0,
            200.0,
            s.ipd_mm,
            "{:.0f} mm",
            self._on_ipd_change,
            steps=185,
            default=d.ipd_mm,
        )
        self._sync_depth_mode_widgets()

        _, self.popout_slider, _ = self._add_labeled_slider(
            c_sbs,
            "Convergence / Pop-Out (0=Window, 1=Pop)",
            0.0,
            1.0,
            s.pop_out,
            "{:.2f}",
            self._on_popout_change,
            steps=20,
            default=d.pop_out,
        )
        _, self.gamma_slider, _ = self._add_labeled_slider(
            c_sbs,
            "Depth Curve Gamma",
            0.5,
            2.0,
            s.depth_gamma,
            "{:.2f}",
            self._on_gamma_change,
            steps=30,
            default=d.depth_gamma,
        )
        _, self.maxdisp_slider, _ = self._add_labeled_slider(
            c_sbs,
            "Safety Max Disparity Cap",
            1.5,
            8.0,
            s.max_disparity_pct,
            "{:.1f}%",
            self._on_maxdisp_change,
            steps=65,
            default=d.max_disparity_pct,
        )

        self.fill_menu = self._add_labeled_menu(
            c_sbs,
            "Hole Fill",
            [lbl for lbl, _ in FILL_MAP],
            _label_for(FILL_MAP, s.fill_method),
            self._on_fill_change,
        )
        self.edge_menu = self._add_labeled_menu(
            c_sbs,
            "Edge Borders",
            [lbl for lbl, _ in EDGE_MAP],
            _label_for(EDGE_MAP, s.edge_mode),
            self._on_edge_change,
        )
        self.warp_menu = self._add_labeled_menu(
            c_sbs,
            "Warp Symmetry",
            [lbl for lbl, _ in WARP_MAP],
            _label_for(WARP_MAP, s.warp_mode),
            self._on_warp_change,
        )
        ctk.CTkFrame(c_sbs, height=4, fg_color="transparent").pack()

        # ---- Card 3: Depth Pro 2 Model ----
        c_dp2 = self._section_card(self.sidebar, "3. Apple Depth Pro 2 Engine")
        ctk.CTkLabel(
            c_dp2,
            text="Model: Depth Pro 2 H — Max Quality (872M)",
            anchor="w",
            font=("DejaVu Sans", 11, "bold"),
            text_color="#c4b5fd",
        ).pack(fill="x", padx=10, pady=(0, 3))
        dl_row = ctk.CTkFrame(c_dp2, fg_color="transparent")
        dl_row.pack(fill="x", padx=10, pady=(2, 4))
        self.model_cache_lbl = ctk.CTkLabel(
            dl_row,
            text="Cached: ...",
            anchor="w",
            font=("DejaVu Sans", 10),
            text_color="#94a3b8",
        )
        self.model_cache_lbl.pack(side="left", fill="x", expand=True)
        self.dl_all_btn = ctk.CTkButton(
            dl_row,
            text="Download Model",
            width=142,
            height=24,
            font=("DejaVu Sans", 10, "bold"),
            fg_color="#1f538d",
            hover_color="#2766ad",
            command=self._download_all_models_async,
        )
        self.dl_all_btn.pack(side="right")
        self._refresh_model_cache_ui()

        vram_row = ctk.CTkFrame(c_dp2, fg_color="transparent")
        vram_row.pack(fill="x", padx=10, pady=(0, 4))
        self.vram_lbl = ctk.CTkLabel(
            vram_row,
            text="VRAM: Idle (0 MB)",
            anchor="w",
            font=("DejaVu Sans Mono", 10),
            text_color="#94a3b8",
        )
        self.vram_lbl.pack(side="left", fill="x", expand=True)
        self.unload_btn = ctk.CTkButton(
            vram_row,
            text="Unload Model",
            width=102,
            height=24,
            font=("DejaVu Sans", 10, "bold"),
            fg_color="#7f1d1d",
            hover_color="#991b1b",
            command=self._unload_model_clicked,
        )
        self.unload_btn.pack(side="right", padx=(6, 0))
        self._refresh_vram_ui()
        self.prec_menu = self._add_labeled_menu(
            c_dp2,
            "Precision",
            ["auto", "fp16", "bf16", "fp32"],
            s.precision,
            self._on_prec_change,
        )

        # MP4-render-only engine settings (enabled only when Source = Video File)
        mp4_box = ctk.CTkFrame(c_dp2, fg_color="transparent")
        mp4_box.pack(fill="x")
        self._mp4_engine_box = mp4_box
        ctk.CTkLabel(
            mp4_box,
            text="MP4 render settings (Video File only)",
            anchor="w",
            font=("DejaVu Sans", 10),
            text_color="#94a3b8",
        ).pack(fill="x", padx=10, pady=(6, 0))
        self.infer_res_menu = self._add_labeled_menu(
            mp4_box,
            "Depth Resolution",
            [lbl for lbl, _ in INFER_RES_MAP],
            _label_for(INFER_RES_MAP, s.inference_max_dim),
            self._on_infer_res_change,
        )
        self.tmode_menu = self._add_labeled_menu(
            mp4_box,
            "MP4 Temporal Mode",
            ["buffered", "unbuffered"],
            s.temporal_mode,
            self._on_tmode_change,
        )
        _, self.window_slider, _ = self._add_labeled_slider(
            mp4_box,
            "MP4 Temporal Window (frames)",
            1,
            16,
            s.window,
            "{:.0f} f",
            self._on_window_change,
            steps=15,
            default=d.window,
        )
        _, self.overlap_slider, _ = self._add_labeled_slider(
            mp4_box,
            "MP4 Clip Overlap (frames)",
            0,
            8,
            s.overlap,
            "{:.0f} f",
            self._on_overlap_change,
            steps=8,
            default=d.overlap,
        )
        ctk.CTkFrame(c_dp2, height=4, fg_color="transparent").pack()

        # ---- Card 4: FFmpeg Export ----
        c_enc = self._section_card(self.sidebar, "4. FFmpeg Encoding (Video File only)")
        self._enc_card = c_enc
        self.encoder_menu = self._add_labeled_menu(
            c_enc,
            "Video Encoder",
            [lbl for lbl, _ in ENCODER_MAP],
            _label_for(ENCODER_MAP, s.encoder),
            self._on_encoder_change,
        )
        _, self.crf_slider, _ = self._add_labeled_slider(
            c_enc,
            "Quality (CRF / CQ — lower = sharper)",
            14,
            28,
            s.crf,
            "{:.0f}",
            self._on_crf_change,
            steps=14,
            default=d.crf,
        )
        _, self.skip_slider, _ = self._add_labeled_slider(
            c_enc,
            "Frame Skip (1 = all frames)",
            1,
            4,
            s.frame_skip,
            "{:.0f}x",
            self._on_skip_change,
            steps=3,
            default=d.frame_skip,
        )

        sw_row1 = ctk.CTkFrame(c_enc, fg_color="transparent")
        sw_row1.pack(fill="x", padx=10, pady=(4, 2))
        self.keep_audio_var = ctk.BooleanVar(value=s.keep_audio)
        ctk.CTkSwitch(
            sw_row1,
            text="Preserve Original Audio",
            variable=self.keep_audio_var,
            command=lambda: setattr(STATE.settings, "keep_audio", bool(self.keep_audio_var.get())),
            font=("DejaVu Sans", 11),
        ).pack(side="left")

        sw_row2 = ctk.CTkFrame(c_enc, fg_color="transparent")
        sw_row2.pack(fill="x", padx=10, pady=(2, 2))
        self.save_depth_var = ctk.BooleanVar(value=s.save_depth_video)
        ctk.CTkSwitch(
            sw_row2,
            text="Also Save Depth Map MP4",
            variable=self.save_depth_var,
            command=lambda: setattr(STATE.settings, "save_depth_video", bool(self.save_depth_var.get())),
            font=("DejaVu Sans", 11),
        ).pack(side="left")

        sw_row3 = ctk.CTkFrame(c_enc, fg_color="transparent")
        sw_row3.pack(fill="x", padx=10, pady=(2, 8))
        self.live_prev_var = ctk.BooleanVar(value=s.live_render_preview)
        ctk.CTkSwitch(
            sw_row3,
            text="Live Preview While Rendering",
            variable=self.live_prev_var,
            command=lambda: setattr(STATE.settings, "live_render_preview", bool(self.live_prev_var.get())),
            font=("DejaVu Sans", 11),
        ).pack(side="left")

    def _build_workspace(self) -> None:
        s = STATE.settings

        # ---- Row 0: Preview View Toolbar ----
        topbar = ctk.CTkFrame(self.workspace, height=40, border_width=1, border_color="#2a313d")
        topbar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.view_seg = ctk.CTkSegmentedButton(
            topbar,
            values=["SBS", "Anaglyph", "Depth", "Original"],
            command=self._set_preview_view,
            height=28,
            font=("DejaVu Sans", 11, "bold"),
        )
        self.view_seg.set(s.preview_view)
        self.view_seg.pack(side="left", padx=8, pady=6)

        self.preview_btn = ctk.CTkButton(
            topbar,
            text="Preview Frame",
            width=118,
            height=28,
            command=lambda: self._request_preview(force_depth=True),
        )
        self.preview_btn.pack(side="left", padx=(4, 4), pady=6)

        self.live_play_btn = ctk.CTkButton(
            topbar,
            text="Live Play (P)",
            width=105,
            height=28,
            fg_color="#16a34a",
            hover_color="#15803d",
            command=self._on_toggle_live_play,
        )
        self.live_play_btn.pack(side="left", padx=(0, 4), pady=6)

        self.auto_prev_var = ctk.BooleanVar(value=s.auto_preview)
        ctk.CTkSwitch(
            topbar,
            text="Auto-Scrub",
            variable=self.auto_prev_var,
            command=lambda: setattr(STATE.settings, "auto_preview", bool(self.auto_prev_var.get())),
            font=("DejaVu Sans", 11),
            switch_width=32,
            switch_height=16,
        ).pack(side="left", padx=6)

        self.diag_lbl = ctk.CTkLabel(
            topbar,
            text="Ready — F11 for borderless fullscreen | P to live play",
            font=("DejaVu Sans Mono", 10),
            text_color="#94a3b8",
            anchor="e",
        )
        self.diag_lbl.pack(side="right", padx=10, fill="x", expand=True)

        # ---- Row 1: Quality label + Live Settings Readout ----
        preset_bar = ctk.CTkFrame(self.workspace, height=38, border_width=1, border_color="#2a313d")
        preset_bar.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        ctk.CTkLabel(
            preset_bar,
            text="Quality:",
            font=("DejaVu Sans", 11, "bold"),
            text_color="#93c5fd",
        ).pack(side="left", padx=(8, 5), pady=5)
        ctk.CTkLabel(
            preset_bar,
            text=str(QUALITY_PRESET["short"]),
            fg_color="#9333ea",
            corner_radius=6,
            width=124,
            height=26,
            font=("DejaVu Sans", 10, "bold"),
            text_color="#ffffff",
        ).pack(side="left", padx=2, pady=5)

        self.live_hud_var = ctk.BooleanVar(value=s.show_live_hud)
        ctk.CTkSwitch(
            preset_bar,
            text="Live HUD (I)",
            variable=self.live_hud_var,
            command=self._on_live_hud_switch,
            font=("DejaVu Sans", 10),
            switch_width=30,
            switch_height=15,
        ).pack(side="right", padx=(6, 8), pady=5)

        self.live_settings_lbl = ctk.CTkLabel(
            preset_bar,
            text="",
            font=("DejaVu Sans Mono", 10),
            text_color="#cbd5e1",
            anchor="e",
        )
        self.live_settings_lbl.pack(side="right", padx=(6, 4), fill="x", expand=True)

        # ---- Row 2: Main Aspect-Preserving Preview Canvas ----
        self.preview_canvas = AspectImageCanvas(
            self.workspace,
            background="#0d1014",
            placeholder="Select a video and click 'Preview Frame' or press F11 for Borderless Fullscreen\nHotkeys: Q-Y Size | U Raw | I Info HUD | ↑/↓ 3D Depth | [/] Pop-Out | P/Space Live Play | A Aspect",
        )
        self.preview_canvas.grid(row=2, column=0, sticky="nsew", pady=(0, 6))

        # ---- Row 3: Native VideoTimeline + Frame Step Controls ----
        tl_card = ctk.CTkFrame(self.workspace, border_width=1, border_color="#2a313d")
        tl_card.grid(row=3, column=0, sticky="ew", pady=(0, 6))

        self.timeline = VideoTimeline(
            tl_card,
            on_seek=self._on_timeline_seek,
            on_range_change=self._on_timeline_range,
            on_scrub_release=self._on_timeline_release,
        )
        self.timeline.pack(fill="x", padx=8, pady=(8, 4))

        step_bar = ctk.CTkFrame(tl_card, fg_color="transparent")
        step_bar.pack(fill="x", padx=8, pady=(0, 7))
        for txt, delta in (
            ("<< -5s", -150),
            ("< -1s", -30),
            ("-1f", -1),
            ("+1f", 1),
            ("+1s >", 30),
            ("+5s >>", 150),
        ):
            ctk.CTkButton(
                step_bar,
                text=txt,
                width=64,
                height=24,
                font=("DejaVu Sans", 10),
                fg_color="#2b3340",
                hover_color="#3b4759",
                command=lambda d=delta: self._step_frame(d),
            ).pack(side="left", padx=2)

        ctk.CTkButton(
            step_bar,
            text="Set 5s Test Clip",
            width=115,
            height=24,
            font=("DejaVu Sans", 10),
            fg_color="#334155",
            hover_color="#475569",
            command=self._set_5s_clip,
        ).pack(side="right", padx=2)
        ctk.CTkButton(
            step_bar,
            text="Full Video Range",
            width=120,
            height=24,
            font=("DejaVu Sans", 10),
            fg_color="#334155",
            hover_color="#475569",
            command=self.timeline.reset_range,
        ).pack(side="right", padx=2)

        # ---- Row 4: Render Controls, Progress & Saved Outputs ----
        render_card = self._render_box

        act_row = ctk.CTkFrame(render_card, fg_color="transparent")
        act_row.pack(fill="x", pady=(6, 4))

        self.start_btn = ctk.CTkButton(
            act_row,
            text="Start SBS Video Render",
            height=30,
            font=("DejaVu Sans", 12, "bold"),
            fg_color="#16a34a",
            hover_color="#15803d",
            command=self._start_render,
        )
        self.start_btn.pack(fill="x", pady=(0, 4))
        act_row2 = ctk.CTkFrame(render_card, fg_color="transparent")
        act_row2.pack(fill="x", pady=(0, 4))

        self.stop_btn = ctk.CTkButton(
            act_row2,
            text="Stop & Save Partial",
            width=150,
            height=30,
            font=("DejaVu Sans", 11, "bold"),
            fg_color="#b91c1c",
            hover_color="#991b1b",
            state="disabled",
            command=self._stop_render,
        )
        self.stop_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.play_btn = ctk.CTkButton(
            act_row2,
            text="Play Output (Fullscreen)",
            width=150,
            height=30,
            font=("DejaVu Sans", 11, "bold"),
            fg_color="#1f538d",
            hover_color="#2766ad",
            command=self._play_selected_output,
        )
        self.play_btn.pack(side="left", fill="x", expand=True)

        self.progress_bar = ctk.CTkProgressBar(render_card, height=10)
        self.progress_bar.set(0.0)
        self.progress_bar.pack(fill="x", pady=(4, 4))

        self.status_lbl = ctk.CTkLabel(
            render_card,
            text="Idle",
            anchor="w",
            justify="left",
            font=("DejaVu Sans Mono", 10),
            text_color="#cbd5e1",
            wraplength=345,
        )
        self.status_lbl.pack(fill="x", pady=(0, 4))

        # Saved outputs quick row
        out_row = ctk.CTkFrame(render_card, fg_color="transparent")
        out_row.pack(fill="x", pady=(2, 0))
        out_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(out_row, text="Saved SBS", width=74, anchor="w", font=("DejaVu Sans", 11)).grid(row=0, column=0, sticky="w")
        self.saved_var = ctk.StringVar(value="(none)")
        self.saved_menu = ctk.CTkOptionMenu(
            out_row,
            variable=self.saved_var,
            values=["(none)"],
            width=180,
            height=26,
            dynamic_resizing=False,
            font=("DejaVu Sans", 11),
        )
        self.saved_menu.grid(row=0, column=1, sticky="ew", padx=(0, 6))
        ctk.CTkButton(
            out_row,
            text="Refresh",
            width=75,
            height=26,
            fg_color="#334155",
            hover_color="#475569",
            command=self._refresh_saved_outputs,
        ).grid(row=0, column=2, sticky="e")
        self._apply_live_mode_ui()

    # ------------------------------------------------------------------
    # Hotkeys & Borderless Fullscreen Controls
    # ------------------------------------------------------------------

    def _bind_hotkeys(self) -> None:
        self.root.bind("<F11>", lambda _e: self._toggle_fullscreen_preview())
        self.root.bind("<Escape>", lambda _e: self._on_escape_key())
        self.root.bind("<Up>", lambda _e: self._on_adjust_strength(0.2))
        self.root.bind("<Down>", lambda _e: self._on_adjust_strength(-0.2))
        self.root.bind("<bracketright>", lambda _e: self._on_adjust_popout(0.05))
        self.root.bind("<bracketleft>", lambda _e: self._on_adjust_popout(-0.05))
        self.root.bind("<comma>", lambda _e: self._on_adjust_gamma(-0.05))
        self.root.bind("<period>", lambda _e: self._on_adjust_gamma(0.05))
        self.root.bind("<less>", lambda _e: self._on_adjust_gamma(-0.05))
        self.root.bind("<greater>", lambda _e: self._on_adjust_gamma(0.05))
        self.root.bind("<minus>", lambda _e: self._on_adjust_maxdisp(-0.2))
        self.root.bind("<equal>", lambda _e: self._on_adjust_maxdisp(0.2))
        self.root.bind("<plus>", lambda _e: self._on_adjust_maxdisp(0.2))
        self.root.bind("<KP_Subtract>", lambda _e: self._on_adjust_maxdisp(-0.2))
        self.root.bind("<KP_Add>", lambda _e: self._on_adjust_maxdisp(0.2))
        self.root.bind("<KeyPress-p>", lambda _e: self._on_toggle_live_play())
        self.root.bind("<KeyPress-P>", lambda _e: self._on_toggle_live_play())
        self.root.bind("<space>", lambda _e: self._on_toggle_live_play())
        self.root.bind("<KeyPress-a>", lambda _e: self._on_cycle_aspect())
        self.root.bind("<KeyPress-A>", lambda _e: self._on_cycle_aspect())
        self.root.bind("<KeyPress-i>", lambda _e: self._toggle_live_hud())
        self.root.bind("<KeyPress-I>", lambda _e: self._toggle_live_hud())
        self.root.bind("<KeyPress-u>", lambda _e: self._toggle_live_raw())
        self.root.bind("<KeyPress-U>", lambda _e: self._toggle_live_raw())
        for ti, key in enumerate("qwerty"):
            self.root.bind(f"<KeyPress-{key}>", lambda _e, i=ti: self._set_live_size_tier(i))
            self.root.bind(f"<KeyPress-{key.upper()}>", lambda _e, i=ti: self._set_live_size_tier(i))

    def _on_root_step(self, delta: int) -> None:
        if self.fs_window.active:
            self._on_fullscreen_step(delta)
        else:
            self._step_frame(delta)

    def _on_escape_key(self) -> None:
        if self._model_loading:
            self._download_cancel.set()
            self.diag_lbl.configure(text="Cancelling model download/load...")
        if self.fs_window.active:
            self.fs_window.close_fullscreen()
        elif self._live_playing:
            self._stop_live_playback()
            self.diag_lbl.configure(text="Live 3D playback stopped.")

    def _toggle_fullscreen_preview(self) -> None:
        if self.fs_window.active:
            self.fs_window.close_fullscreen()
        else:
            self._open_fullscreen_preview()

    def _open_fullscreen_preview(self) -> None:
        if (
            self._live_playing
            and self._live_source_mode == "window"
            and self._active_window_src is not None
            and self._active_window_src.kind == "window"
        ):
            self.fs_window.open_fullscreen(
                passthrough_wid=int(self._active_window_src.ident),
                passthrough_title=self._active_window_src.title,
            )
            self._refresh_live_overlay_hud()
            return
        if not STATE.video_path or not STATE.video_info:
            messagebox.showinfo("No Video", "Please click 'Select Video...' and choose a video first.")
            return
        self.fs_window.open_fullscreen()
        self._refresh_live_overlay_hud()
        if STATE.last_left_img is None or STATE.last_right_img is None:
            self._display_current_view()
            if not STATE.is_rendering:
                self._request_preview(force_depth=True)
        else:
            self._display_current_view()

    def _on_fullscreen_close(self) -> None:
        self._stop_live_playback()
        self.timeline.set_position(STATE.current_frame)
        self.root.lift()
        self.root.focus_force()

    def _flash_hud(self, text: str, duration_ms: int = 1600) -> None:
        if self.fs_window.active:
            self.fs_window.flash_hud(text, duration_ms=duration_ms)
        self.diag_lbl.configure(text=text)

    def _on_cycle_aspect(self) -> None:
        order = [m for m, _ in ASPECT_MODES]
        cur = STATE.settings.fullscreen_aspect
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "fit"
        STATE.settings.fullscreen_aspect = nxt
        self.fs_window.sync_aspect_label(nxt)
        self._display_current_view()
        self._flash_hud(f"Aspect: {_aspect_label(nxt)}")

    def _on_fullscreen_step(self, delta: int) -> None:
        if not STATE.video_info:
            return
        self._stop_live_playback()
        new_pos = min(self.timeline.maximum, max(0, self.timeline.position + delta))
        self.timeline.set_position(new_pos)
        STATE.current_frame = new_pos
        self._flash_hud(f"Frame {new_pos} / {self.timeline.maximum} — computing 3D...", duration_ms=1400)
        self._request_preview(force_depth=True)

    def _on_adjust_strength(self, delta: float) -> None:
        if STATE.settings.depth_mode == "metric":
            ipd_delta = 5.0 if delta > 0 else -5.0
            new_ipd = round(min(200.0, max(15.0, STATE.settings.ipd_mm + ipd_delta)), 1)
            STATE.settings.ipd_mm = new_ipd
            self.ipd_slider.set(new_ipd)
            self.ipd_slider._command(new_ipd)
            self._flash_hud(f"Virtual IPD: {new_ipd:.0f} mm", duration_ms=1200)
        else:
            new_val = round(min(6.0, max(0.5, STATE.settings.stereo_strength_pct + delta)), 1)
            STATE.settings.stereo_strength_pct = new_val
            self.strength_slider.set(new_val)
            self.strength_slider._command(new_val)
            self._flash_hud(f"3D Strength: {new_val:.1f}%", duration_ms=1200)

    def _on_adjust_popout(self, delta: float) -> None:
        new_val = round(min(1.0, max(0.0, STATE.settings.pop_out + delta)), 2)
        STATE.settings.pop_out = new_val
        self.popout_slider.set(new_val)
        self.popout_slider._command(new_val)
        self._flash_hud(f"Pop-Out / Convergence: {new_val:.2f}", duration_ms=1200)

    def _on_adjust_gamma(self, delta: float) -> None:
        new_val = round(min(2.0, max(0.5, STATE.settings.depth_gamma + delta)), 2)
        STATE.settings.depth_gamma = new_val
        self.gamma_slider.set(new_val)
        self.gamma_slider._command(new_val)
        hint = "BG boost" if new_val < 0.98 else ("FG pop" if new_val > 1.02 else "Linear")
        self._flash_hud(f"Depth Curve Gamma: {new_val:.2f} ({hint})", duration_ms=1300)

    def _on_adjust_maxdisp(self, delta: float) -> None:
        new_val = round(min(8.0, max(1.5, STATE.settings.max_disparity_pct + delta)), 1)
        STATE.settings.max_disparity_pct = new_val
        self.maxdisp_slider.set(new_val)
        self.maxdisp_slider._command(new_val)
        self._flash_hud(f"Safety Max Disparity Cap: {new_val:.1f}%", duration_ms=1300)

    def _stop_live_audio(self) -> None:
        proc, self._live_audio_proc = self._live_audio_proc, None
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass

            def _reap(p=proc) -> None:
                try:
                    p.wait(timeout=0.5)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass

            threading.Thread(target=_reap, daemon=True).start()

    def _start_live_audio(self, video_path: str, start_sec: float) -> None:
        self._stop_live_audio()
        if not STATE.settings.keep_audio or not (STATE.video_info and STATE.video_info.has_audio):
            return
        ffplay = find_tool("ffplay")
        if not ffplay:
            return
        cmd = [
            ffplay,
            "-nodisp",
            "-vn",
            "-autoexit",
            "-loglevel",
            "quiet",
        ]
        if start_sec > 0.0:
            cmd.extend(["-ss", f"{start_sec:.3f}"])
        cmd.append(str(video_path))
        try:
            self._live_audio_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self._live_audio_proc = None

    def _stop_live_playback(self) -> None:
        self._live_play_stop.set()
        self._download_cancel.set()
        self._live_playing = False
        self._stop_live_audio()
        if not self._closing:
            try:
                if hasattr(self, "live_play_btn"):
                    self.live_play_btn.configure(text="Live Play (P)", fg_color="#16a34a", hover_color="#15803d")
                if hasattr(self, "live_win_btn"):
                    self.live_win_btn.configure(text=LIVE_BTN_IDLE_TEXT, fg_color="#0f766e", hover_color="#115e59")
            except Exception:
                pass

    def _set_live_mode(self, mode: str) -> None:
        """Set Source to "window" or "file", sync the toggle, and enable/disable the matching controls."""
        self._live_source_mode = mode
        if hasattr(self, "live_mode_seg"):
            self.live_mode_seg.set("Window / Cam" if mode == "window" else "Video File")
        self._apply_live_mode_ui()

    def _apply_live_mode_ui(self) -> None:
        """Input Video card is only usable in Video File mode; window picker only in Window / Cam mode."""
        file_mode = self._live_source_mode == "file"
        if hasattr(self, "_src_card"):
            self._set_widget_tree_enabled(self._src_card, file_mode)
        if hasattr(self, "_win_row"):
            self._set_widget_tree_enabled(self._win_row, not file_mode)
        for box_name in ("_mp4_engine_box", "_enc_card"):
            if hasattr(self, box_name):
                self._set_widget_tree_enabled(getattr(self, box_name), file_mode)
        if hasattr(self, "_render_box") and hasattr(self, "stop_btn"):
            self._set_widget_tree_enabled(self._render_box, file_mode)
            if file_mode:
                self.start_btn.configure(state="disabled" if STATE.is_rendering else "normal")
            # Stop must stay usable for as long as a render is running, whatever the Source.
            self.stop_btn.configure(state="normal" if STATE.is_rendering else "disabled")
        if hasattr(self, "live_win_btn"):
            self.live_win_btn.configure(state="disabled" if STATE.is_rendering else "normal")

    def _set_widget_tree_enabled(self, widget, enabled: bool) -> None:
        for child in widget.winfo_children():
            if isinstance(child, (ctk.CTkButton, ctk.CTkOptionMenu, ctk.CTkSlider, ctk.CTkSwitch, ctk.CTkCheckBox)):
                child.configure(state="normal" if enabled else "disabled")
            elif isinstance(child, ctk.CTkLabel):
                if not hasattr(child, "_enabled_text_color"):
                    child._enabled_text_color = child.cget("text_color")  # type: ignore[attr-defined]
                child.configure(text_color=child._enabled_text_color if enabled else "#4b5563")  # type: ignore[attr-defined]
            self._set_widget_tree_enabled(child, enabled)

    def _on_live_mode_change(self, choice: str) -> None:
        new_mode = "window" if choice == "Window / Cam" else "file"
        if new_mode == self._live_source_mode:
            return
        was_playing = self._live_playing
        was_fs = self.fs_window.active
        if was_playing:
            self._stop_live_playback()
            time.sleep(0.05)
        self._set_live_mode(new_mode)
        if was_playing:
            self._toggle_live_sbs(fullscreen=was_fs)

    def _on_live_window_selected(self, _lbl: str) -> None:
        """Picking a window/camera switches Live Input to Window / Cam automatically."""
        if self.live_src_var.get() in self._live_sources_map:
            self._set_live_mode("window")

    def _refresh_live_sources(self) -> None:
        sources = list_all_live_sources()
        self._live_sources_map = {src.label: src for src in sources}
        labels = [src.label for src in sources]
        if not labels:
            self.live_src_menu.configure(values=["(no windows found)"])
            self.live_src_var.set("(no windows found)")
            return
        cur = self.live_src_var.get()
        self.live_src_menu.configure(values=labels)
        if cur in self._live_sources_map:
            self.live_src_var.set(cur)
        else:
            self.live_src_var.set(labels[0])

    def _on_live_depth_change(self, lbl: str) -> None:
        STATE.settings.live_depth_dim = int(_value_for(LIVE_DEPTH_MAP, lbl))
        self._sync_preset_ui()

    def _toggle_live_sbs(self, fullscreen: bool = False) -> None:
        """Unified Live SBS toggle: works on EITHER the selected MP4 file OR the selected window/webcam."""
        if self._live_playing:
            if fullscreen and not self.fs_window.active:
                if (
                    self._live_source_mode == "window"
                    and self._active_window_src is not None
                    and self._active_window_src.kind == "window"
                ):
                    self.fs_window.open_fullscreen(
                        passthrough_wid=int(self._active_window_src.ident),
                        passthrough_title=self._active_window_src.title,
                    )
                else:
                    self.fs_window.open_fullscreen()
                self._refresh_live_overlay_hud()
                return
            self._stop_live_playback()
            if self._live_source_mode == "file":
                self.timeline.set_position(STATE.current_frame)
            self._flash_hud("Paused  |  P/Space: Resume  |  ↑/↓: Depth  |  [/]: Pop-Out  |  Esc: Exit", duration_ms=1800)
            return

        if STATE.is_rendering:
            messagebox.showinfo("Render Active", "Stop the active MP4 render before starting Live SBS.")
            return
        if self._model_loading and not self._preview_busy:
            self._flash_hud("Model is currently downloading/loading — press Esc or Stop to cancel.", duration_ms=2000)
            return

        # Preempt any in-flight single-frame preview so Live SBS starts immediately
        if self._preview_busy:
            self._preview_req_id += 1

        if self._live_source_mode == "window":
            self._start_live_window_sbs(fullscreen=fullscreen)
        else:
            self._start_live_file_sbs(fullscreen=fullscreen)

    def _show_focus_tip(self, title: str) -> bool:
        """Explain Esc / F10 before window fullscreen. Returns False if the user cancels."""
        dlg = ctk.CTkToplevel(self.root)
        dlg.title("Live Fullscreen — Keyboard")
        dlg.resizable(False, False)
        dlg.transient(self.root)
        short_t = (title or "the window")[:40]
        ctk.CTkLabel(
            dlg,
            text=(
                "Your keyboard stays with the 3D view:\n"
                "   •  Esc  exits fullscreen\n\n"
                f"To control the window you're streaming ({short_t}),\n"
                "for play, pause, seek or games:\n"
                "   •  press F10 to send your keys to that window\n"
                "   •  press F10 again to get them back, then Esc to exit\n\n"
                "Press H in fullscreen to see every keyboard shortcut."
            ),
            justify="left",
            anchor="w",
            font=("DejaVu Sans", 12),
        ).pack(fill="x", padx=18, pady=(16, 10))
        dont_show = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(dlg, text="Don't show this again", variable=dont_show, font=("DejaVu Sans", 11)).pack(
            anchor="w", padx=18, pady=(0, 10)
        )
        result = {"ok": False}

        def _close(ok: bool) -> None:
            result["ok"] = ok
            if ok and dont_show.get():
                STATE.settings.hide_focus_tip = True
                STATE.settings.save()
            dlg.destroy()

        btns = ctk.CTkFrame(dlg, fg_color="transparent")
        btns.pack(fill="x", padx=18, pady=(0, 16))
        ctk.CTkButton(btns, text="Start Live Fullscreen", fg_color="#0f766e", hover_color="#115e59",
                      command=lambda: _close(True)).pack(side="right")
        ctk.CTkButton(btns, text="Cancel", width=80, fg_color="#334155", hover_color="#475569",
                      command=lambda: _close(False)).pack(side="right", padx=(0, 8))
        dlg.bind("<Return>", lambda _e: _close(True))
        dlg.bind("<Escape>", lambda _e: _close(False))
        dlg.protocol("WM_DELETE_WINDOW", lambda: _close(False))
        dlg.update_idletasks()
        x = self.root.winfo_rootx() + 20
        y = self.root.winfo_rooty() + 120
        dlg.geometry(f"+{x}+{y}")
        dlg.after(50, lambda: (dlg.lift(), dlg.focus_force(), dlg.grab_set()))
        self.root.wait_window(dlg)
        return result["ok"]

    def _start_live_window_sbs(self, fullscreen: bool = False) -> None:
        """Stream real-time Depth Pro 2 SBS directly from a selected X11 window or camera."""
        lbl = self.live_src_var.get()
        src = self._live_sources_map.get(lbl)
        if src is None:
            self._refresh_live_sources()
            src = self._live_sources_map.get(self.live_src_var.get())
        if src is None:
            messagebox.showinfo(
                "No Capture Window Found",
                "Open a window (e.g. YouTube in Firefox or Firefox Picture-in-Picture) and click ↻ Refresh, "
                "or switch Live Input to 'Video File'.",
            )
            return

        self._active_window_src = src
        is_target_win = src.kind == "window"
        if fullscreen and not self.fs_window.active:
            if is_target_win:
                if not STATE.settings.hide_focus_tip and not self._show_focus_tip(src.title):
                    return
                self.fs_window.open_fullscreen(passthrough_wid=int(src.ident), passthrough_title=src.title)
            else:
                self.fs_window.open_fullscreen()

        self._set_live_mode("window")
        self._live_play_stop.clear()
        self._download_cancel.clear()
        self._live_playing = True
        self._model_loading = True
        self.live_win_btn.configure(text="Stop Live  (Esc)", fg_color="#d97706", hover_color="#b45309")
        self.live_play_btn.configure(text="Pause (P)", fg_color="#d97706", hover_color="#b45309")
        if fullscreen and is_target_win:
            self.diag_lbl.configure(
                text=f"Live Window SBS: {src.title[:30]}  |  Esc: Exit  |  F10: Send keys to window"
            )
        else:
            self._flash_hud(
                f"Live Window SBS: {src.title[:34]}  |  ↑/↓: Depth  |  [/]: Pop-Out  |  A: Aspect  |  Esc: Exit",
                duration_ms=2400,
            )

        def _dl_cb(frac: float, msg: str) -> None:
            self._ui_queue.put(("download_progress", (frac, msg)))

        prev_thread = self._preview_thread if self._preview_busy else None

        def _window_worker() -> None:
            if prev_thread is not None and prev_thread.is_alive():
                prev_thread.join(timeout=4.0)
            capturer = ThreadedCaptureStream(
                lambda: (
                    WindowStreamCapturer(int(src.ident))
                    if src.kind == "window"
                    else CameraStreamCapturer(int(src.ident))
                )
            )
            model = None
            stream = None
            inv_d = None
            loaded_key: tuple[str, str] | None = None
            dev_lbl = ""
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            mean_t = None
            std_t = None
            last_infer_shape: tuple[int, int] | None = None
            last_live_win: int = 0
            last_cap_seq: int = 0
            try:
                normalizer = TemporalDepthNormalizer(ema_alpha=0.05)
                fps_t0 = time.perf_counter()
                fps_frames = 0
                cur_fps_val = 0.0

                while not self._live_play_stop.is_set():
                    s = STATE.settings
                    want_key = (s.model_name, s.precision)
                    if model is None or want_key != loaded_key:
                        if model is not None:
                            self._ui_queue.put((
                                "live_model_switching",
                                f"Switching Live SBS -> {want_key[0]} ({s.live_depth_dim}px)...",
                            ))
                        stream = None
                        inv_d = None
                        model = None
                        last_infer_shape = None
                        self._model_loading = True
                        ENGINE.unload()
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        model, _transform, dev_lbl = ENGINE.load(
                            want_key[0],
                            want_key[1],
                            download_cb=_dl_cb,
                            cancel_event=self._download_cancel,
                        )
                        loaded_key = want_key
                        self._model_loading = False
                        device = next(model.parameters()).device
                        mean_t = torch.tensor((0.485, 0.456, 0.406), device=device, dtype=torch.float32).view(3, 1, 1)
                        std_t = torch.tensor((0.229, 0.224, 0.225), device=device, dtype=torch.float32).view(3, 1, 1)
                        normalizer.reset()
                        fps_t0 = time.perf_counter()
                        fps_frames = 0
                        cur_fps_val = 0.0
                        self._ui_queue.put(("live_model_switched", (want_key[0], dev_lbl)))

                    last_cap_seq, bgra = capturer.get_latest(last_cap_seq, timeout=0.05)
                    if capturer.window_closed:
                        self._ui_queue.put((
                            "window_closed",
                            f"Captured window '{src.title[:32]}' was closed — click ↻ Refresh and pick a window.",
                        ))
                        break
                    if bgra is None:
                        continue

                    s = STATE.settings
                    if s.crop_top_pct or s.crop_bottom_pct or s.crop_left_pct or s.crop_right_pct:
                        bgra = apply_crop_pct(
                            bgra,
                            top_pct=s.crop_top_pct,
                            bottom_pct=s.crop_bottom_pct,
                            left_pct=s.crop_left_pct,
                            right_pct=s.crop_right_pct,
                        )

                    h, w = bgra.shape[:2]
                    if h < 32 or w < 32:
                        time.sleep(0.03)
                        continue

                    max_dim = max(256, int(s.live_depth_dim))
                    sc = min(1.0, max_dim / float(max(h, w)))
                    nw = max(32, int(round(w * sc)) // 32 * 32)
                    nh = max(32, int(round(h * sc)) // 32 * 32)
                    cur_live_win = max(2, min(4, int(s.live_window_frames)))

                    if stream is None or last_infer_shape != (nh, nw) or last_live_win != cur_live_win:
                        stream = None
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        stream = FastLiveDepthStream(model, window=cur_live_win)
                        last_infer_shape = (nh, nw)
                        last_live_win = cur_live_win
                        normalizer.reset()

                    scfg = s.to_stereo_config()
                    view_mode = s.preview_view
                    aspect_mode = s.fullscreen_aspect if self.fs_window.active else "fit"
                    swap_eyes = scfg.sbs_format == "cross_eye_sbs"
                    cw, ch = self._live_canvas_size
                    eye_wh = compute_canvas_eye_size(w, h, cw, ch, aspect_mode) if view_mode == "SBS" else None

                    with torch.no_grad():
                        bgra_c = bgra if bgra.flags.c_contiguous else np.ascontiguousarray(bgra)
                        t_bgra = torch.from_numpy(bgra_c).to(device, non_blocking=True)
                        # Channel-first gather -> contiguous RGB (same values, one copy fewer than [:, :, idx].permute)
                        rgb_f = t_bgra.permute(2, 0, 1)[[2, 1, 0]].float().div_(255.0)
                        x_in = F.interpolate(rgb_f.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False)[0]
                        raw_mode = getattr(self, "_live_raw", False)
                        rgb_lo = x_in if raw_mode else None
                        x_in = x_in.sub(mean_t).div_(std_t) if raw_mode else x_in.sub_(mean_t).div_(std_t)

                        preds = stream.step(x_in)
                        if not preds:
                            continue
                        inv_d = preds[-1]["inverse_depth"].detach()

                        if raw_mode and view_mode == "SBS":
                            left, right = render_stereo_pair_tensor(rgb_lo, inv_d, scfg, normalizer=normalizer, fast_live=True)
                            precomposed = compose_stereo_canvas_gpu(
                                left, right, canvas_w=cw, canvas_h=ch, aspect_mode=aspect_mode, swap_eyes=swap_eyes
                            )
                        elif view_mode == "SBS":
                            left, right = render_stereo_pair_tensor(
                                rgb_f, inv_d, scfg, normalizer=normalizer, target_eye_wh=eye_wh, fast_live=True
                            )
                            precomposed = compose_stereo_canvas_gpu(
                                left,
                                right,
                                canvas_w=cw,
                                canvas_h=ch,
                                aspect_mode=aspect_mode,
                                swap_eyes=swap_eyes,
                            )
                        elif view_mode == "Anaglyph":
                            left, right = render_stereo_pair_tensor(rgb_f, inv_d, scfg, normalizer=normalizer)
                            precomposed = compose_stereo_output(left, right, "anaglyph")
                        elif view_mode == "Depth":
                            precomposed = colorize_inverse_depth(inv_d)
                        else:
                            precomposed = (rgb_f.clamp(0.0, 1.0).permute(1, 2, 0) * 255.0).byte().cpu().numpy()

                    fps_frames += 1
                    now = time.perf_counter()
                    fps_text = None
                    active_m = loaded_key[0] if loaded_key else s.model_name
                    if (now - fps_t0) >= 0.5 or fps_frames == 1:
                        cur_fps_val = fps_frames / max(1e-3, now - fps_t0)
                        if (now - fps_t0) >= 0.5:
                            fps_t0 = now
                            fps_frames = 0
                        fps_text = (
                            f"LIVE Window ({active_m}): {src.title[:26]} ({w}×{h} -> {nw}×{nh}) | "
                            f"{cur_fps_val:.1f} FPS | {dev_lbl}" + (" | RAW no-upscale" if raw_mode else "")
                        )

                    # Avoid wasted ~9 ms/frame BGRA->RGB CPU copy; convert lazily only if paused & re-warped.
                    with self._stream_lock:
                        self._latest_stream_payload = (
                            "gpu_live",
                            None,
                            bgra_c,
                            inv_d,
                            (nw, nh),
                            view_mode,
                            precomposed,
                            fps_text,
                            cur_fps_val,
                            active_m,
                        )
            except torch.cuda.OutOfMemoryError:
                stream = None
                inv_d = None
                model = None
                ENGINE.unload()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._ui_queue.put((
                    "error",
                    f"GPU out of memory ({STATE.settings.model_name} @ {STATE.settings.live_depth_dim}px). "
                    "Lower Live Depth Size (Q/W/E for 384/448/512px).",
                ))
            except Exception as exc:
                LOGGER.exception("Live window SBS failed")
                self._ui_queue.put(("error", f"Live window error: {exc}"))
            finally:
                capturer.close()
                self._model_loading = False
                self._live_playing = False
                self._ui_queue.put(("live_stopped", None))

        threading.Thread(target=_window_worker, daemon=True).start()

    def _start_live_file_sbs(self, fullscreen: bool = False) -> None:
        """Stream real-time GPU Depth Pro 2 SBS directly from the selected MP4 file (no pre-render!)."""
        if not STATE.video_path or not STATE.video_info:
            messagebox.showinfo("No Video", "Please click 'Select Video...' and choose a video first.")
            return

        if fullscreen and not self.fs_window.active:
            self.fs_window.open_fullscreen()

        self._set_live_mode("file")
        self._live_play_stop.clear()
        self._download_cancel.clear()
        self._live_playing = True
        self._model_loading = True
        self.live_win_btn.configure(text="Stop Live  (Esc)", fg_color="#d97706", hover_color="#b45309")
        self.live_play_btn.configure(text="Pause (P)", fg_color="#d97706", hover_color="#b45309")
        self._flash_hud(
            f"Live File SBS: {Path(STATE.video_path).name}  |  ↑/↓: Depth  |  [/]: Pop-Out  |  A: Aspect  |  Esc: Exit",
            duration_ms=2400,
        )

        video_path = STATE.video_path
        info = STATE.video_info
        start_f = STATE.current_frame
        range_start = self.timeline.start
        range_end = self.timeline.end
        if start_f < range_start or start_f >= range_end:
            start_f = range_start
        def _dl_cb(frac: float, msg: str) -> None:
            self._ui_queue.put(("download_progress", (frac, msg)))

        prev_thread = self._preview_thread if self._preview_busy else None

        def _file_live_worker() -> None:
            if prev_thread is not None and prev_thread.is_alive():
                prev_thread.join(timeout=4.0)
            model = None
            stream = None
            inv_d = None
            loaded_key: tuple[str, str] | None = None
            dev_lbl = ""
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            mean_t = None
            std_t = None
            try:
                normalizer = TemporalDepthNormalizer(ema_alpha=0.05)
                cur_start_f = start_f
                fps_t0 = time.perf_counter()
                fps_frames = 0
                cur_fps_val = 0.0

                def _ensure_live_model(announce: bool = True) -> None:
                    nonlocal model, stream, inv_d, loaded_key, dev_lbl, device, mean_t, std_t, fps_t0, fps_frames, cur_fps_val
                    s_cur = STATE.settings
                    want = (s_cur.model_name, s_cur.precision)
                    if model is not None and want == loaded_key:
                        return
                    if announce and model is not None:
                        self._ui_queue.put((
                            "live_model_switching",
                            f"Switching Live SBS -> {want[0]} ({s_cur.live_depth_dim}px)...",
                        ))
                    stream = None
                    inv_d = None
                    model = None
                    self._model_loading = True
                    ENGINE.unload()
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    model, _transform, dev_lbl = ENGINE.load(
                        want[0],
                        want[1],
                        download_cb=_dl_cb,
                        cancel_event=self._download_cancel,
                    )
                    loaded_key = want
                    self._model_loading = False
                    device = next(model.parameters()).device
                    mean_t = torch.tensor((0.485, 0.456, 0.406), device=device, dtype=torch.float32).view(3, 1, 1)
                    std_t = torch.tensor((0.229, 0.224, 0.225), device=device, dtype=torch.float32).view(3, 1, 1)
                    fps_t0 = time.perf_counter()
                    fps_frames = 0
                    cur_fps_val = 0.0
                    self._ui_queue.put(("live_model_switched", (want[0], dev_lbl)))

                _ensure_live_model(announce=False)

                while not self._live_play_stop.is_set():
                    stream = None
                    last_infer_shape: tuple[int, int] | None = None
                    last_live_win: int = 0
                    start_sec = cur_start_f / max(info.fps, 1e-3)
                    end_sec = (range_end + 1) / max(info.fps, 1e-3)

                    self._start_live_audio(video_path, start_sec)
                    wall_start = time.monotonic()

                    with av.open(video_path) as container:
                        vstream = container.streams.video[0]
                        if start_sec > 0.0 and vstream.time_base is not None:
                            try:
                                container.seek(int(start_sec / float(vstream.time_base)), stream=vstream, backward=True)
                            except av.AVError:
                                pass

                        decoded_any = False
                        for frame in container.decode(video=0):
                            if self._live_play_stop.is_set():
                                break

                            s = STATE.settings
                            if (s.model_name, s.precision) != loaded_key:
                                _ensure_live_model(announce=True)
                                last_infer_shape = None
                                last_live_win = 0
                                if self._live_play_stop.is_set():
                                    break

                            if frame.pts is not None and vstream.time_base is not None:
                                t_sec = float(frame.pts * vstream.time_base)
                                if t_sec < start_sec - 0.05:
                                    continue
                                if t_sec > end_sec + 0.05:
                                    break
                                cur_f = int(round(t_sec * info.fps))
                            else:
                                cur_f = STATE.current_frame + 1
                                t_sec = cur_f / max(info.fps, 1e-3)

                            decoded_any = True

                            rel_t = max(0.0, t_sec - start_sec)
                            elapsed = time.monotonic() - wall_start
                            if rel_t < elapsed - 0.055:
                                continue
                            if rel_t > elapsed + 0.005:
                                wait_s = min(0.035, rel_t - elapsed)
                                if self._live_play_stop.wait(wait_s):
                                    break

                            rgb = upright(frame)
                            s = STATE.settings
                            if s.crop_top_pct or s.crop_bottom_pct or s.crop_left_pct or s.crop_right_pct:
                                rgb = apply_crop_pct(
                                    rgb,
                                    top_pct=s.crop_top_pct,
                                    bottom_pct=s.crop_bottom_pct,
                                    left_pct=s.crop_left_pct,
                                    right_pct=s.crop_right_pct,
                                )

                            h, w = rgb.shape[:2]
                            max_dim = max(256, int(s.live_depth_dim))
                            sc = min(1.0, max_dim / float(max(h, w)))
                            nw = max(32, int(round(w * sc)) // 32 * 32)
                            nh = max(32, int(round(h * sc)) // 32 * 32)
                            cur_live_win = max(2, min(4, int(s.live_window_frames)))

                            if stream is None or last_infer_shape != (nh, nw) or last_live_win != cur_live_win:
                                stream = None
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                stream = FastLiveDepthStream(model, window=cur_live_win)
                                last_infer_shape = (nh, nw)
                                last_live_win = cur_live_win

                            scfg = s.to_stereo_config()
                            view_mode = s.preview_view
                            aspect_mode = s.fullscreen_aspect if self.fs_window.active else "fit"
                            swap_eyes = scfg.sbs_format == "cross_eye_sbs"
                            cw, ch = self._live_canvas_size
                            eye_wh = compute_canvas_eye_size(w, h, cw, ch, aspect_mode) if view_mode == "SBS" else None

                            with torch.no_grad():
                                rgb_f = (
                                    torch.from_numpy(np.ascontiguousarray(rgb))
                                    .to(device, non_blocking=True)
                                    .permute(2, 0, 1)
                                    .contiguous()  # uint8 reorder is cheaper than a float32 one later
                                    .float()
                                    .div_(255.0)
                                )
                                x_in = F.interpolate(rgb_f.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False)[0]
                                raw_mode = getattr(self, "_live_raw", False)
                                rgb_lo = x_in if raw_mode else None
                                x_in = x_in.sub(mean_t).div_(std_t) if raw_mode else x_in.sub_(mean_t).div_(std_t)

                                preds = stream.step(x_in)
                                if not preds:
                                    continue
                                inv_d = preds[-1]["inverse_depth"].detach()

                                if raw_mode and view_mode == "SBS":
                                    left, right = render_stereo_pair_tensor(rgb_lo, inv_d, scfg, normalizer=normalizer, fast_live=True)
                                    precomposed = compose_stereo_canvas_gpu(
                                        left, right, canvas_w=cw, canvas_h=ch, aspect_mode=aspect_mode, swap_eyes=swap_eyes
                                    )
                                elif view_mode == "SBS":
                                    left, right = render_stereo_pair_tensor(
                                        rgb_f, inv_d, scfg, normalizer=normalizer, target_eye_wh=eye_wh, fast_live=True
                                    )
                                    precomposed = compose_stereo_canvas_gpu(
                                        left,
                                        right,
                                        canvas_w=cw,
                                        canvas_h=ch,
                                        aspect_mode=aspect_mode,
                                        swap_eyes=swap_eyes,
                                    )
                                elif view_mode == "Anaglyph":
                                    left, right = render_stereo_pair_tensor(rgb_f, inv_d, scfg, normalizer=normalizer)
                                    precomposed = compose_stereo_output(left, right, "anaglyph")
                                elif view_mode == "Depth":
                                    precomposed = colorize_inverse_depth(inv_d)
                                else:
                                    precomposed = rgb

                            fps_frames += 1
                            now = time.perf_counter()
                            fps_text = None
                            active_m = loaded_key[0] if loaded_key else s.model_name
                            if (now - fps_t0) >= 0.5 or fps_frames == 1:
                                cur_fps_val = fps_frames / max(1e-3, now - fps_t0)
                                if (now - fps_t0) >= 0.5:
                                    fps_t0 = now
                                    fps_frames = 0
                                fps_text = (
                                    f"LIVE File ({active_m}): {Path(video_path).name} @ {t_sec:.1f}s ({nw}×{nh}) | "
                                    f"{cur_fps_val:.1f} FPS | {dev_lbl}" + (" | RAW no-upscale" if raw_mode else "")
                                )

                            with self._stream_lock:
                                self._latest_stream_payload = (
                                    "gpu_live",
                                    cur_f,
                                    rgb,
                                    inv_d,
                                    (nw, nh),
                                    view_mode,
                                    precomposed,
                                    fps_text,
                                    cur_fps_val,
                                    active_m,
                                )

                        if not decoded_any:
                            break
                    self._stop_live_audio()
                    cur_start_f = range_start
            except torch.cuda.OutOfMemoryError:
                stream = None
                inv_d = None
                model = None
                ENGINE.unload()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._ui_queue.put((
                    "error",
                    f"GPU out of memory ({STATE.settings.model_name} @ {STATE.settings.live_depth_dim}px). "
                    "Lower Live Depth Size (Q/W/E for 384/448/512px).",
                ))
            except Exception as exc:
                LOGGER.warning("Live file SBS stopped: %s", exc)
                self._ui_queue.put(("error", f"Live file SBS error: {exc}"))
            finally:
                self._stop_live_audio()
                self._model_loading = False
                self._live_playing = False
                self._ui_queue.put(("live_stopped", None))

        threading.Thread(target=_file_live_worker, daemon=True).start()

    def _on_toggle_live_play(self) -> None:
        """Toggle unified Live SBS playback (Video File or Window / Cam)."""
        self._toggle_live_sbs(fullscreen=self.fs_window.active)

    # ------------------------------------------------------------------
    # Settings callbacks (with ~49ms instant stereo re-warp on cached depth!)
    # ------------------------------------------------------------------

    def _sync_depth_mode_widgets(self) -> None:
        is_metric = STATE.settings.depth_mode == "metric"
        if is_metric:
            self.strength_box.pack_forget()
            if not self.ipd_box.winfo_ismapped():
                self.ipd_box.pack(fill="x", padx=10, pady=(3, 4), after=self.depth_mode_seg.master)
        else:
            self.ipd_box.pack_forget()
            if not self.strength_box.winfo_ismapped():
                self.strength_box.pack(fill="x", padx=10, pady=(3, 4), after=self.depth_mode_seg.master)

    def _schedule_fast_stereo_rewarp(self) -> None:
        if self._depth_cache_data is None or STATE.is_rendering or self._live_playing:
            return
        if self._stereo_debounce_id is not None:
            self.root.after_cancel(self._stereo_debounce_id)
        self._stereo_debounce_id = self.root.after(45, self._rewarp_from_cache)

    def _on_format_change(self, lbl: str) -> None:
        STATE.settings.sbs_format = _value_for(FORMAT_MAP, lbl)
        self._update_video_info_label()
        self._schedule_fast_stereo_rewarp()

    def _on_depth_mode_change(self, choice: str) -> None:
        STATE.settings.depth_mode = "metric" if choice == "Metric IPD" else "adaptive"
        self._sync_depth_mode_widgets()
        self._schedule_fast_stereo_rewarp()

    def _set_live_size_tier(self, ti: int) -> None:
        """Q/W/E/R/T/Y: jump straight to a live depth size tier."""
        if ti < 0 or ti >= len(LIVE_SIZE_TIERS):
            return
        if STATE.is_rendering:
            self._flash_hud("Stop active MP4 render before changing live size.", duration_ms=1800)
            return
        s = STATE.settings
        new_dim, t_lbl = LIVE_SIZE_TIERS[ti]
        s.live_depth_dim = int(new_dim)
        self.live_depth_menu.set(_label_for(LIVE_DEPTH_MAP, s.live_depth_dim))
        self._sync_preset_ui()
        key_lbl = "QWERTY"[ti]
        msg = f"Live Size {key_lbl}: {new_dim}px ({t_lbl}) — {s.model_name}  |  Q W E R T Y = 384→960"
        self.status_lbl.configure(text=msg)
        self._flash_hud(msg, duration_ms=2200)

    def _toggle_live_raw(self) -> None:
        """U: experiment — warp at the live depth size and show it unscaled (no depth/RGB upscaling)."""
        self._live_raw = not getattr(self, "_live_raw", False)
        msg = (
            "RAW: no upscaling — warping at Live Depth Size, stretched to fit screen (Press U to restore)"
            if self._live_raw
            else "Upscaling ON — normal full-resolution output (Press U for raw)"
        )
        self.status_lbl.configure(text=msg)
        self._flash_hud(msg, duration_ms=1800)

    def _toggle_live_hud(self) -> None:
        STATE.settings.show_live_hud = not STATE.settings.show_live_hud
        if hasattr(self, "live_hud_var"):
            self.live_hud_var.set(STATE.settings.show_live_hud)
        self.fs_window.sync_hud_button(STATE.settings.show_live_hud)
        self._refresh_live_overlay_hud()
        state_txt = "ON" if STATE.settings.show_live_hud else "OFF"
        self._flash_hud(f"Live Settings Overlay HUD: {state_txt}  (Press I to toggle)", duration_ms=1400)

    def _on_live_hud_switch(self) -> None:
        STATE.settings.show_live_hud = bool(self.live_hud_var.get())
        self.fs_window.sync_hud_button(STATE.settings.show_live_hud)
        self._refresh_live_overlay_hud()

    def _sync_preset_ui(self) -> None:
        s = STATE.settings
        self.fs_window.sync_hud_button(s.show_live_hud)

        if hasattr(self, "live_settings_lbl"):
            res_str = "Native" if s.inference_max_dim == 0 else f"{s.inference_max_dim}px"
            self.live_settings_lbl.configure(
                text=(
                    f"{s.model_name} | Live {s.live_depth_dim}px | Render {res_str} | "
                    f"{s.temporal_mode} w{s.window}/o{s.overlap} | {s.precision} | CRF {s.crf}"
                )
            )
        self._refresh_live_overlay_hud()

    def _format_live_overlay_lines(self) -> tuple[str, str]:
        s = STATE.settings
        preset_tag = _preset_tag(s)
        res_str = "Native" if s.inference_max_dim == 0 else f"{s.inference_max_dim}px"
        stereo_str = (
            f"IPD {s.ipd_mm:.0f}mm" if s.depth_mode == "metric" else f"3D {s.stereo_strength_pct:.1f}%"
        )

        if self._live_switching_msg:
            line1 = f"[{preset_tag}]  {self._live_switching_msg}"
        elif self._live_playing:
            wh = self._last_live_infer_wh
            wh_s = f"{wh[0]}×{wh[1]}" if wh else f"{s.live_depth_dim}px"
            fps_s = f"{self._last_live_fps:.1f} FPS" if self._last_live_fps > 0 else "starting..."
            line1 = f"[{preset_tag}]  {self._last_live_model_name}  |  Live {wh_s} (w{s.live_window_frames})  |  {fps_s}"
        else:
            wh = self._depth_cache_data[5] if self._depth_cache_data is not None else None
            wh_s = f"{wh[0]}×{wh[1]}" if wh else res_str
            line1 = f"[{preset_tag}]  {s.model_name}  |  Depth {wh_s}  |  Live {s.live_depth_dim}px"

        line2 = (
            f"Render: {res_str} · {s.temporal_mode} w{s.window}/o{s.overlap} · CRF {s.crf}"
            f"  |  {stereo_str} · Pop {s.pop_out:.2f} · Gam {s.depth_gamma:.2f} · Cap {s.max_disparity_pct:.1f}%"
        )
        return line1, line2

    def _refresh_live_overlay_hud(self) -> None:
        if not hasattr(self, "preview_canvas"):
            return
        if not STATE.settings.show_live_hud:
            self.preview_canvas.set_overlay(None)
            self.fs_window.set_live_overlay(None)
            return
        line1, line2 = self._format_live_overlay_lines()
        if not self.fs_window.active:
            # Main window is hidden during fullscreen; skip drawing its HUD.
            self.preview_canvas.set_overlay(line1, line2, stereo_split=False)
        self.fs_window.set_live_overlay(line1, line2)

    def _on_strength_change(self, v: float) -> None:
        STATE.settings.stereo_strength_pct = round(float(v), 2)
        self._schedule_fast_stereo_rewarp()
        self._refresh_live_overlay_hud()

    def _on_ipd_change(self, v: float) -> None:
        STATE.settings.ipd_mm = round(float(v), 1)
        self._schedule_fast_stereo_rewarp()
        self._refresh_live_overlay_hud()

    def _on_popout_change(self, v: float) -> None:
        STATE.settings.pop_out = round(float(v), 2)
        self._schedule_fast_stereo_rewarp()
        self._refresh_live_overlay_hud()

    def _on_gamma_change(self, v: float) -> None:
        STATE.settings.depth_gamma = round(float(v), 2)
        self._schedule_fast_stereo_rewarp()
        self._refresh_live_overlay_hud()

    def _on_maxdisp_change(self, v: float) -> None:
        STATE.settings.max_disparity_pct = round(float(v), 2)
        self._schedule_fast_stereo_rewarp()
        self._refresh_live_overlay_hud()

    def _on_fill_change(self, lbl: str) -> None:
        STATE.settings.fill_method = _value_for(FILL_MAP, lbl)
        self._schedule_fast_stereo_rewarp()

    def _on_edge_change(self, lbl: str) -> None:
        STATE.settings.edge_mode = _value_for(EDGE_MAP, lbl)
        self._schedule_fast_stereo_rewarp()

    def _on_warp_change(self, lbl: str) -> None:
        STATE.settings.warp_mode = _value_for(WARP_MAP, lbl)
        self._schedule_fast_stereo_rewarp()

    def _invalidate_depth_cache(self) -> None:
        self._depth_cache_key = None
        self._depth_cache_data = None

    def _refresh_model_cache_ui(self) -> None:
        if not hasattr(self, "model_cache_lbl"):
            return
        if is_model_downloaded(MODEL_NAME):
            self.model_cache_lbl.configure(
                text="Model cached locally",
                text_color="#4ade80",
            )
            self.dl_all_btn.configure(
                text="Model Ready",
                state="disabled",
                fg_color="#1f2937",
            )
        else:
            self.model_cache_lbl.configure(
                text="Model not downloaded yet (~3.3 GB)",
                text_color="#fbbf24",
            )
            if self._model_loading:
                self.dl_all_btn.configure(
                    text="Cancel Download",
                    state="normal",
                    fg_color="#b91c1c",
                    hover_color="#991b1b",
                )
            else:
                self.dl_all_btn.configure(
                    text="Download Model",
                    state="normal",
                    fg_color="#1f538d",
                    hover_color="#2766ad",
                )

    def _refresh_vram_ui(self) -> None:
        """Update live CUDA VRAM readout & Unload Model button state."""
        if not hasattr(self, "vram_lbl"):
            return
        loaded_key = getattr(ENGINE, "_loaded_key", None)
        has_model = loaded_key is not None and getattr(ENGINE, "_model", None) is not None
        if torch.cuda.is_available():
            try:
                app_mb = torch.cuda.memory_allocated() / (1024 * 1024)
                res_mb = torch.cuda.memory_reserved() / (1024 * 1024)
                free_b, total_b = torch.cuda.mem_get_info()
                used_gb = (total_b - free_b) / (1024 ** 3)
                tot_gb = total_b / (1024 ** 3)
                used_pct = (total_b - free_b) / max(1, total_b)
                if has_model:
                    m_short = str(loaded_key[0]).replace("depthpro2-", "").upper()
                    txt = f"VRAM ({m_short}): {app_mb:.0f}MB · {used_gb:.1f}/{tot_gb:.1f}GB"
                elif res_mb > 32:
                    txt = f"VRAM: {res_mb:.0f}MB · {used_gb:.1f}/{tot_gb:.1f}GB"
                else:
                    txt = f"VRAM: Idle · {used_gb:.1f}/{tot_gb:.1f}GB GPU"
                color = "#f59e0b" if used_pct > 0.80 else ("#38bdf8" if has_model else "#4ade80")
            except Exception:
                txt = "VRAM: CUDA active"
                color = "#94a3b8"
        else:
            txt = f"Model: {loaded_key[0]} (CPU)" if has_model else "Model: Unloaded (CPU)"
            color = "#38bdf8" if has_model else "#4ade80"
        self.vram_lbl.configure(text=txt, text_color=color)
        can_unload = (has_model or self._depth_cache_data is not None) and not STATE.is_rendering
        if hasattr(self, "unload_btn"):
            self.unload_btn.configure(
                state="normal" if can_unload else "disabled",
                fg_color="#7f1d1d" if can_unload else "#252c36",
            )

    def _unload_model_clicked(self) -> None:
        """Stop live playback (if active) and release Depth Pro 2 + cached depth tensors from GPU VRAM."""
        if STATE.is_rendering:
            self.status_lbl.configure(text="Stop active MP4 render before unloading model.")
            return
        was_live = self._live_playing
        if was_live:
            self._stop_live_playback()

        def _do_unload() -> None:
            if was_live:
                # Wait briefly for worker thread to exit and release its local model/stream refs
                deadline = time.monotonic() + 2.0
                while self._live_playing and time.monotonic() < deadline:
                    time.sleep(0.03)
            with self._stream_lock:
                self._latest_stream_payload = None
            self._depth_cache_key = None
            self._depth_cache_data = None
            ENGINE.unload(blocking=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._ui_queue.put(("model_unloaded", None))

        threading.Thread(target=_do_unload, daemon=True).start()

    def _download_all_models_async(self) -> None:
        if self._model_loading:
            self._download_cancel.set()
            self.status_lbl.configure(text="Cancelling model download...")
            return
        if STATE.is_rendering or self._live_playing:
            messagebox.showinfo("Busy", "Stop the active render or live stream before downloading the model.")
            return
        self._model_loading = True
        self._download_cancel.clear()
        self.progress_bar.set(0.0)
        self._refresh_model_cache_ui()
        self.status_lbl.configure(text="Starting Depth Pro 2 H model download...")

        def _cb(frac: float, msg: str) -> None:
            self._ui_queue.put(("download_progress", (frac, msg)))

        def _worker() -> None:
            try:
                download_all_models(progress_cb=_cb, cancel_event=self._download_cancel)
                self._ui_queue.put(("models_downloaded", "Depth Pro 2 H model is ready!"))
            except Exception as exc:
                self._ui_queue.put(("models_download_err", str(exc)))
            finally:
                self._model_loading = False

        threading.Thread(target=_worker, daemon=True).start()

    def _on_infer_res_change(self, lbl: str) -> None:
        STATE.settings.inference_max_dim = int(_value_for(INFER_RES_MAP, lbl))
        self._invalidate_depth_cache()
        self._sync_preset_ui()

    def _on_tmode_change(self, val: str) -> None:
        STATE.settings.temporal_mode = val
        self._sync_preset_ui()

    def _on_prec_change(self, val: str) -> None:
        STATE.settings.precision = val
        self._invalidate_depth_cache()
        self._sync_preset_ui()

    def _on_window_change(self, v: float) -> None:
        STATE.settings.window = int(round(v))
        self._sync_preset_ui()

    def _on_overlap_change(self, v: float) -> None:
        STATE.settings.overlap = int(round(v))
        self._sync_preset_ui()

    def _on_encoder_change(self, lbl: str) -> None:
        STATE.settings.encoder = _value_for(ENCODER_MAP, lbl)

    def _on_crf_change(self, v: float) -> None:
        STATE.settings.crf = int(round(v))
        self._sync_preset_ui()

    def _on_skip_change(self, v: float) -> None:
        STATE.settings.frame_skip = int(round(v))

    # ------------------------------------------------------------------
    # Video selection & timeline
    # ------------------------------------------------------------------

    def _choose_video_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Input 2D Video",
            initialdir=str(OUTPUT_DIR),
            filetypes=[
                ("Video Files", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mpg *.mpeg"),
                ("All Files", "*.*"),
            ],
        )
        if path:
            self._load_video(path, trigger_preview=False)

    def _load_video(self, path: str, trigger_preview: bool = False, switch_to_file_mode: bool = True) -> None:
        try:
            info = probe_video(path)
        except Exception as exc:
            messagebox.showerror("Video Error", f"Could not open video:\n{exc}")
            return

        self._stop_live_playback()
        if switch_to_file_mode:
            self._set_live_mode("file")
        STATE.video_path = path
        STATE.video_info = info
        self._invalidate_depth_cache()
        STATE.last_original_img = None
        STATE.last_left_img = None
        STATE.last_right_img = None
        STATE.last_sbs_img = None
        STATE.last_anaglyph_img = None
        STATE.last_depth_img = None

        self.timeline.reset(max(2, info.frame_count), info.fps)
        STATE.current_frame = self.timeline.position
        STATE.range_start_frame = self.timeline.start
        STATE.range_end_frame = self.timeline.end
        self._update_video_info_label()

        if trigger_preview:
            self._request_preview(force_depth=True)

    def _load_initial_raw_frame(self) -> None:
        if not STATE.video_path or not STATE.video_info:
            return
        try:
            t_sec = STATE.current_frame / max(STATE.video_info.fps, 1e-3)
            rgb, _ = extract_frame_at_time(STATE.video_path, t_sec)
            STATE.last_original_img = rgb
            self.preview_canvas.set_image(rgb)
            self.diag_lbl.configure(
                text=f"{Path(STATE.video_path).name} (f{STATE.current_frame}) — F11 Fullscreen | P Live Play"
            )
        except Exception:
            pass

    def _update_video_info_label(self) -> None:
        info = STATE.video_info
        if not info:
            self.video_info_lbl.configure(text="No video selected")
            return
        ow, oh = output_dimensions(info.width, info.height, STATE.settings.sbs_format)  # type: ignore[arg-type]
        audio_s = "Audio: Yes" if info.has_audio else "Audio: No"
        self.video_info_lbl.configure(
            text=(
                f"{Path(info.path).name}\n"
                f"{info.width}×{info.height} @ {info.fps:.2f} fps | {info.duration:.1f}s ({info.frame_count}f) | {audio_s}\n"
                f"Target Output: {ow}×{oh} ({STATE.settings.sbs_format})"
            )
        )

    def _on_timeline_seek(self, frame: int) -> None:
        STATE.current_frame = frame

    def _on_timeline_range(self, start: int, end: int) -> None:
        STATE.range_start_frame = start
        STATE.range_end_frame = end
        STATE.current_frame = self.timeline.position

    def _on_timeline_release(self, frame: int) -> None:
        STATE.current_frame = frame
        if STATE.settings.auto_preview:
            self._request_preview(force_depth=True)
        else:
            self._show_raw_frame_async(frame)

    def _step_frame(self, delta: int) -> None:
        if not STATE.video_info:
            return
        self._stop_live_playback()
        new_pos = min(self.timeline.maximum, max(0, self.timeline.position + delta))
        self.timeline.set_position(new_pos)
        STATE.current_frame = new_pos
        if STATE.settings.auto_preview:
            self._request_preview(force_depth=True)
        else:
            self._show_raw_frame_async(new_pos)

    def _set_5s_clip(self) -> None:
        if not STATE.video_info:
            return
        start = self.timeline.position
        end = min(self.timeline.maximum, start + int(round(5.0 * STATE.video_info.fps)))
        if end <= start:
            start = max(0, end - int(round(5.0 * STATE.video_info.fps)))
        self.timeline.set_range(start, end)
        STATE.range_start_frame = start
        STATE.range_end_frame = end

    def _show_raw_frame_async(self, frame_idx: int) -> None:
        if not STATE.video_path or not STATE.video_info or STATE.is_rendering:
            return
        path = STATE.video_path
        t_sec = frame_idx / max(STATE.video_info.fps, 1e-3)

        def _job() -> None:
            try:
                rgb, _ = extract_frame_at_time(path, t_sec)
                self._ui_queue.put(("raw_frame", (frame_idx, rgb)))
            except Exception:
                pass

        threading.Thread(target=_job, daemon=True).start()

    # ------------------------------------------------------------------
    # Preview rendering (Depth Pro 2 + fast cached stereo re-warp)
    # ------------------------------------------------------------------

    def _set_preview_view(self, view: str) -> None:
        STATE.settings.preview_view = view
        if self.view_seg.get() != view:
            self.view_seg.set(view)
        self.fs_window.sync_view_selector(view)
        self._display_current_view()
        self._refresh_live_overlay_hud()

    def _current_view_image(self) -> np.ndarray | None:
        v = STATE.settings.preview_view
        img = None
        if v == "SBS":
            img = STATE.last_sbs_img if STATE.last_sbs_img is not None else STATE.last_original_img
        elif v == "Anaglyph":
            img = STATE.last_anaglyph_img if STATE.last_anaglyph_img is not None else STATE.last_original_img
        elif v == "Depth":
            img = STATE.last_depth_img if STATE.last_depth_img is not None else STATE.last_original_img
        else:
            img = STATE.last_original_img
        if img is not None and img.ndim == 3 and img.shape[2] == 4:
            return np.ascontiguousarray(img[:, :, 2::-1])
        return img

    def _display_current_view(self) -> None:
        view = STATE.settings.preview_view
        swap = STATE.settings.sbs_format == "cross_eye_sbs"
        has_eyes = STATE.last_left_img is not None and STATE.last_right_img is not None

        # Main preview pane: exact-aspect stereo L|R when SBS is selected
        if view == "SBS" and has_eyes:
            self.preview_canvas.set_stereo_eyes(
                STATE.last_left_img,
                STATE.last_right_img,
                aspect_mode="fit",
                swap_eyes=swap,
            )
        else:
            self.preview_canvas.set_image(self._current_view_image())

        # Borderless fullscreen window: uses live (cw, ch) and exact aspect ratio!
        if self.fs_window.active:
            if view == "SBS" and has_eyes:
                # If user picked Half-SBS format in dropdown and aspect is still default fit,
                # respect their explicit aspect_mode (default "fit" = exact 1:1 per eye for 3840x2160 / 3840x1080!)
                self.fs_window.show_stereo_eyes(
                    STATE.last_left_img,
                    STATE.last_right_img,
                    aspect_mode=STATE.settings.fullscreen_aspect,
                    swap_eyes=swap,
                )
            else:
                self.fs_window.show_single_image(self._current_view_image())

    def _rewarp_from_cache(self) -> None:
        """Re-synthesize stereo eyes from cached Depth Pro 2 tensor in ~49 ms."""
        self._stereo_debounce_id = None
        if self._depth_cache_data is None or STATE.is_rendering:
            return
        rgb_u8, inv_depth, _depth, f_px_native, actual_t, infer_wh = self._depth_cache_data
        if rgb_u8 is not None and rgb_u8.ndim == 3 and rgb_u8.shape[2] == 4:
            rgb_u8 = np.ascontiguousarray(rgb_u8[:, :, 2::-1])
        stereo_cfg = STATE.settings.to_stereo_config()

        def _job() -> None:
            try:
                t0 = time.perf_counter()
                with torch.no_grad():
                    norm = TemporalDepthNormalizer(ema_alpha=0.0)
                    left, right = render_stereo_pair(rgb_u8, inv_depth, stereo_cfg, normalizer=norm)
                    left_u8 = (left.clamp(0.0, 1.0).permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()
                    right_u8 = (right.clamp(0.0, 1.0).permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()
                    sbs_img = compose_stereo_output(left, right, stereo_cfg.sbs_format)
                    ana_img = compose_stereo_output(left, right, "anaglyph")
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0
                oh, ow = sbs_img.shape[:2]
                diag = (
                    f"Frame @ {actual_t:.2f}s (cached depth {infer_wh[0]}×{infer_wh[1]}) -> "
                    f"{ow}×{oh} ({stereo_cfg.sbs_format}) | Re-warp: {ms:.0f}ms"
                )
                if f_px_native is not None:
                    diag += f" | f={float(f_px_native.item()):.0f}px"
                self._ui_queue.put(("rewarp_done", (left_u8, right_u8, sbs_img, ana_img, diag)))
            except Exception as exc:
                self._ui_queue.put(("error", f"Stereo re-warp failed: {exc}"))

        threading.Thread(target=_job, daemon=True).start()

    def _request_preview(self, force_depth: bool = False) -> None:
        if STATE.is_rendering or self._live_playing or self._model_loading:
            return
        if not STATE.video_path or not STATE.video_info:
            messagebox.showinfo("No Video", "Please click 'Select Video...' and choose a video first.")
            return

        frame_idx = STATE.current_frame
        dcfg = STATE.settings.to_depth_config()
        scfg = STATE.settings.to_stereo_config()
        cache_key = (STATE.video_path, frame_idx, dcfg.model_name, dcfg.inference_max_dim, dcfg.precision)

        if not force_depth and self._depth_cache_key == cache_key and self._depth_cache_data is not None:
            self._rewarp_from_cache()
            return

        self._preview_req_id += 1
        req_id = self._preview_req_id
        path = STATE.video_path
        t_sec = frame_idx / max(STATE.video_info.fps, 1e-3)
        self._model_loading = True
        self._preview_busy = True
        self._download_cancel.clear()
        self.diag_lbl.configure(text=f"Loading / running {dcfg.model_name} on frame {frame_idx}...")
        self.preview_btn.configure(state="disabled")

        def _dl_cb(frac: float, msg: str) -> None:
            self._ui_queue.put(("download_progress", (frac, msg)))

        def _job() -> None:
            try:
                rgb_u8, actual_t = extract_frame_at_time(path, t_sec)
                h, w = rgb_u8.shape[:2]
                model, transform, dev_lbl = ENGINE.load(
                    dcfg.model_name,
                    dcfg.precision,
                    download_cb=_dl_cb,
                    cancel_event=self._download_cancel,
                )

                rgb_infer = rgb_u8
                if dcfg.inference_max_dim > 0 and max(h, w) > dcfg.inference_max_dim:
                    scale = dcfg.inference_max_dim / float(max(h, w))
                    nw = max(32, int(round(w * scale)) // 2 * 2)
                    nh = max(32, int(round(h * scale)) // 2 * 2)
                    rgb_infer = np.array(
                        Image.fromarray(rgb_u8).resize((nw, nh), Image.Resampling.BILINEAR),
                        copy=True,
                    )
                ih, iw = rgb_infer.shape[:2]

                with torch.no_grad():
                    td0 = time.perf_counter()
                    pred = model.infer(transform(rgb_infer))
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    td_ms = (time.perf_counter() - td0) * 1000.0

                    inv_depth = pred["inverse_depth"].detach()
                    depth = pred["depth"].detach() if pred["depth"] is not None else None
                    f_px = pred["focallength_px"].detach() if pred["focallength_px"] is not None else None
                    f_px_native = (f_px * (w / float(iw))) if (f_px is not None and iw != w) else f_px

                    ts0 = time.perf_counter()
                    norm = TemporalDepthNormalizer(ema_alpha=0.0)
                    left, right = render_stereo_pair(rgb_u8, inv_depth, scfg, normalizer=norm)
                    left_u8 = (left.clamp(0.0, 1.0).permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()
                    right_u8 = (right.clamp(0.0, 1.0).permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()
                    sbs_img = compose_stereo_output(left, right, scfg.sbs_format)
                    ana_img = compose_stereo_output(left, right, "anaglyph")
                    depth_img = colorize_inverse_depth(inv_depth)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    ts_ms = (time.perf_counter() - ts0) * 1000.0

                oh, ow = sbs_img.shape[:2]
                diag = (
                    f"Frame @ {actual_t:.2f}s | Depth({iw}×{ih}): {td_ms:.0f}ms | "
                    f"Stereo: {ts_ms:.0f}ms -> {ow}×{oh} | {dev_lbl}"
                )
                if f_px_native is not None:
                    diag += f" | f={float(f_px_native.item()):.0f}px"

                payload = (
                    req_id,
                    cache_key,
                    (rgb_u8, inv_depth, depth, f_px_native, actual_t, (iw, ih)),
                    left_u8,
                    right_u8,
                    sbs_img,
                    ana_img,
                    depth_img,
                    diag,
                )
                self._ui_queue.put(("preview_done", payload))
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._ui_queue.put((
                    "preview_error",
                    "GPU out of memory on preview. Set Depth Resolution to 1280px/960px.",
                ))
            except Exception as exc:
                LOGGER.exception("Preview failed")
                self._ui_queue.put(("preview_error", f"Preview error: {exc}"))
            finally:
                self._preview_busy = False
                if not self._live_playing:
                    self._model_loading = False

        t = threading.Thread(target=_job, daemon=True)
        self._preview_thread = t
        t.start()

    # ------------------------------------------------------------------
    # Full video SBS rendering
    # ------------------------------------------------------------------

    def _start_render(self) -> None:
        if STATE.is_rendering:
            return
        if not STATE.video_path or not STATE.video_info:
            messagebox.showinfo("No Video", "Please click 'Select Video...' and choose a video first.")
            return

        self._stop_live_playback()
        self._invalidate_depth_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        info = STATE.video_info
        start_f = self.timeline.start
        end_f = self.timeline.end
        full_video = (start_f == 0 and end_f >= self.timeline.maximum)
        start_sec = 0.0 if full_video else (start_f / max(info.fps, 1e-3))
        max_dur_sec = 0.0 if full_video else max(0.2, (end_f - start_f + 1) / max(info.fps, 1e-3))

        dcfg = STATE.settings.to_depth_config()
        scfg = STATE.settings.to_stereo_config()
        ocfg = STATE.settings.to_output_config(start_sec=start_sec, max_duration_sec=max_dur_sec)
        input_path = STATE.video_path

        STATE.is_rendering = True
        STATE.cancel_event.clear()
        self._apply_live_mode_ui()
        self.start_btn.configure(state="disabled")
        self.preview_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.progress_bar.set(0.0)
        self.status_lbl.configure(text=f"Starting Depth Pro 2 ({dcfg.model_name}) render...")

        def _prog_cb(done: int, total: int, _fps: float, msg: str) -> None:
            frac = min(1.0, done / max(1, total))
            self._ui_queue.put(("progress", (frac, msg)))

        def _frame_cb(sbs_u8: np.ndarray) -> None:
            if not STATE.settings.live_render_preview:
                return
            with self._live_frame_lock:
                self._latest_live_frame = sbs_u8.copy()

        def _worker() -> None:
            try:
                res = convert_video_to_sbs(
                    input_path=input_path,
                    output_dir=OUTPUT_DIR,
                    depth_cfg=dcfg,
                    stereo_cfg=scfg,
                    out_cfg=ocfg,
                    progress_cb=_prog_cb,
                    cancel_event=STATE.cancel_event,
                    frame_cb=_frame_cb,
                )
                self._ui_queue.put(("render_done", res))
            except Exception as exc:
                LOGGER.exception("Render failed")
                self._ui_queue.put(("render_error", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def _stop_render(self) -> None:
        if STATE.is_rendering:
            STATE.cancel_event.set()
            self.stop_btn.configure(state="disabled")
            self.status_lbl.configure(text="Stopping — flushing current clip and finalizing playable partial MP4...")

    # ------------------------------------------------------------------
    # Saved outputs management
    # ------------------------------------------------------------------

    def _refresh_saved_outputs(self, select_path: str | None = None) -> None:
        files = sorted(OUTPUT_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        self._saved_map: dict[str, str] = {}
        labels = []
        selected_lbl = None
        for f in files:
            mb = f.stat().st_size / (1024 * 1024)
            lbl = f"{f.name} ({mb:.1f} MB)"
            self._saved_map[lbl] = str(f)
            labels.append(lbl)
            if select_path and str(f) == str(select_path):
                selected_lbl = lbl

        if not labels:
            self.saved_menu.configure(values=["(none)"])
            self.saved_var.set("(none)")
        else:
            self.saved_menu.configure(values=labels)
            self.saved_var.set(selected_lbl or labels[0])

    def _play_selected_output(self) -> None:
        lbl = self.saved_var.get()
        path = getattr(self, "_saved_map", {}).get(lbl) or STATE.last_output_video
        if not path or not Path(path).exists():
            messagebox.showinfo("No Output Yet", "Render an SBS video first, then click Play Output.")
            return
        _play_video_fullscreen(path)

    # ------------------------------------------------------------------
    # Main-thread UI event loop poller
    # ------------------------------------------------------------------

    def _poll_ui_queue(self) -> None:
        if self._closing or not self.root.winfo_exists():
            return
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "raw_frame":
                    fidx, rgb = payload  # type: ignore[misc]
                    STATE.last_original_img = rgb
                    if not STATE.is_rendering and STATE.current_frame == fidx:
                        self.preview_canvas.set_image(rgb)
                        if self.fs_window.active:
                            self.fs_window.show_single_image(rgb)
                        self.diag_lbl.configure(
                            text=f"Frame {fidx} (raw) — Preview Frame or P for Live 3D Play"
                        )
                elif kind == "preview_done":
                    (
                        req_id,
                        cache_key,
                        cache_data,
                        left_u8,
                        right_u8,
                        sbs_img,
                        ana_img,
                        depth_img,
                        diag,
                    ) = payload  # type: ignore[misc]
                    self.preview_btn.configure(state="normal")
                    if req_id == self._preview_req_id and not self._live_playing:
                        self._depth_cache_key = cache_key
                        self._depth_cache_data = cache_data
                        STATE.last_original_img = cache_data[0]
                        STATE.last_left_img = left_u8
                        STATE.last_right_img = right_u8
                        STATE.last_sbs_img = sbs_img
                        STATE.last_anaglyph_img = ana_img
                        STATE.last_depth_img = depth_img
                        self.diag_lbl.configure(text=diag)
                        self._display_current_view()
                    self._refresh_model_cache_ui()
                    self._refresh_live_overlay_hud()
                    if (
                        not self._live_playing
                        and not STATE.is_rendering
                        and not self._model_loading
                        and cache_key[2] != STATE.settings.model_name
                    ):
                        self._request_preview(force_depth=True)
                elif kind == "rewarp_done":
                    left_u8, right_u8, sbs_img, ana_img, diag = payload  # type: ignore[misc]
                    STATE.last_left_img = left_u8
                    STATE.last_right_img = right_u8
                    STATE.last_sbs_img = sbs_img
                    STATE.last_anaglyph_img = ana_img
                    self.diag_lbl.configure(text=diag)
                    self._display_current_view()
                elif kind == "live_model_switching":
                    msg = str(payload)
                    self._live_switching_msg = msg
                    self.diag_lbl.configure(text=msg)
                    self.status_lbl.configure(text=msg)
                    self._refresh_live_overlay_hud()
                elif kind == "live_model_switched":
                    m_name, _dev = payload  # type: ignore[misc]
                    self._live_switching_msg = None
                    self._last_live_model_name = str(m_name)
                    self._last_live_fps = 0.0
                    self._refresh_live_overlay_hud()
                elif kind == "live_stopped":
                    self._live_switching_msg = None
                    self._last_live_fps = 0.0
                    self.live_play_btn.configure(text="Live Play (P)", fg_color="#16a34a", hover_color="#15803d")
                    self.live_win_btn.configure(text=LIVE_BTN_IDLE_TEXT, fg_color="#0f766e", hover_color="#115e59")
                    self._refresh_model_cache_ui()
                    self._refresh_live_overlay_hud()
                elif kind == "download_progress":
                    frac, msg = payload  # type: ignore[misc]
                    self.progress_bar.set(frac)
                    self.status_lbl.configure(text=msg)
                    self.diag_lbl.configure(text=msg)
                    if self.fs_window.active:
                        self.fs_window.flash_hud(msg + "  (Esc to Cancel)", duration_ms=1200)
                elif kind == "models_downloaded":
                    msg = str(payload)
                    self.progress_bar.set(1.0)
                    self.status_lbl.configure(text=msg)
                    self.diag_lbl.configure(text=msg)
                    self._refresh_model_cache_ui()
                elif kind == "models_download_err":
                    msg = str(payload)
                    self.status_lbl.configure(text=msg)
                    self.diag_lbl.configure(text=msg)
                    self._refresh_model_cache_ui()
                    if "Cancel" not in msg:
                        messagebox.showerror(
                            "Model Download Failed",
                            f"The model could not be downloaded:\n{msg}\n\n"
                            "Check your internet connection, then click 'Download Model' in section 3 to retry.",
                        )
                elif kind == "window_closed":
                    msg = str(payload)
                    self.status_lbl.configure(text=msg)
                    self.diag_lbl.configure(text=msg)
                    self._refresh_live_sources()
                    if self.fs_window.active:
                        self.fs_window.close_fullscreen()
                elif kind == "preview_error":
                    self.preview_btn.configure(state="normal")
                    self.diag_lbl.configure(text=str(payload))
                    if self.fs_window.active:
                        self.fs_window.flash_hud(str(payload), duration_ms=3000)
                    elif not self._closing and self.root.winfo_exists():
                        messagebox.showerror("Preview Error", str(payload))
                elif kind == "progress":
                    frac, msg = payload  # type: ignore[misc]
                    self.progress_bar.set(frac)
                    self.status_lbl.configure(text=msg)
                elif kind == "render_done":
                    res = payload
                    STATE.is_rendering = False
                    STATE.last_output_video = res.output_video
                    self.preview_btn.configure(state="normal")
                    self._apply_live_mode_ui()
                    self.progress_bar.set(1.0)
                    self.status_lbl.configure(text=res.summary.replace("\n", "  |  "))
                    self._refresh_saved_outputs(select_path=res.output_video)
                    self._refresh_model_cache_ui()
                elif kind == "render_error":
                    STATE.is_rendering = False
                    self.preview_btn.configure(state="normal")
                    self._apply_live_mode_ui()
                    self.status_lbl.configure(text=f"Error: {payload}")
                    if not self._closing and self.root.winfo_exists():
                        messagebox.showerror("Render Failed", str(payload))
                elif kind == "model_unloaded":
                    self._refresh_vram_ui()
                    self.diag_lbl.configure(text="Depth Pro 2 unloaded — GPU VRAM freed.")
                    self.status_lbl.configure(text="Model unloaded — GPU VRAM freed.")
                    self._flash_hud("Model unloaded — GPU VRAM freed", duration_ms=1600)
                elif kind == "error":
                    self.diag_lbl.configure(text=str(payload))
        except queue.Empty:
            pass

        # Keep GPU live composer informed of exact active canvas dimensions (tracks 3840x2160 live!)
        if self.fs_window.active:
            self._live_canvas_size = self.fs_window.canvas_size()
        else:
            cw = max(160, int(self.preview_canvas.winfo_width()))
            ch = max(90, int(self.preview_canvas.winfo_height()))
            self._live_canvas_size = (cw, ch)

        # Drain latest live Depth Pro 2 streaming frame (flat VRAM, zero lag)
        stream_payload = None
        with self._stream_lock:
            if self._latest_stream_payload is not None:
                stream_payload = self._latest_stream_payload
                self._latest_stream_payload = None
        if stream_payload is not None:
            mode_tag = stream_payload[0]
            if mode_tag == "gpu_live":
                _, cur_f, rgb_u8, inv_d, infer_wh, view_mode, precomposed, fps_text, cur_fps_val, active_m = stream_payload
                if cur_f is not None:
                    STATE.current_frame = min(self.timeline.maximum, max(0, cur_f))
                    if not self.fs_window.active:
                        self.timeline.set_position(STATE.current_frame)
                self._depth_cache_key = ("live_stream", cur_f, infer_wh)
                self._depth_cache_data = (rgb_u8, inv_d, None, None, 0.0, infer_wh)
                STATE.last_original_img = rgb_u8
                self._last_live_infer_wh = infer_wh
                self._last_live_model_name = active_m
                if fps_text:
                    # Record FPS only; no per-tick label/HUD redraws (they cost live FPS).
                    self._last_live_fps = float(cur_fps_val)
                if self.fs_window.active:
                    if view_mode == "SBS":
                        self.fs_window.show_precomposed_frame(precomposed)
                    else:
                        self.fs_window.show_single_image(precomposed)
                else:
                    if view_mode == "SBS":
                        self.preview_canvas.set_precomposed_image(precomposed)
                    else:
                        self.preview_canvas.set_image(precomposed)

        # Drain latest live rendered frame during MP4 export
        live_img = None
        with self._live_frame_lock:
            if self._latest_live_frame is not None:
                live_img = self._latest_live_frame
                self._latest_live_frame = None
        if live_img is not None:
            STATE.last_sbs_img = live_img
            if STATE.settings.sbs_format in ("full_sbs", "cross_eye_sbs") and live_img.shape[1] >= 4:
                mid = live_img.shape[1] // 2
                STATE.last_left_img = live_img[:, :mid]
                STATE.last_right_img = live_img[:, mid : mid * 2]
            self._display_current_view()

        now_vram = time.monotonic()
        if (now_vram - self._last_vram_poll_t) >= 0.8:
            self._last_vram_poll_t = now_vram
            self._refresh_vram_ui()

        poll_ms = 8 if self._live_playing else 40
        self.root.after(poll_ms, self._poll_ui_queue)

    def _on_close(self) -> None:
        if STATE.is_rendering:
            if not messagebox.askyesno(
                "Render In Progress",
                "An SBS render is currently running. Stop it and close the application?",
            ):
                return
            STATE.cancel_event.set()
        self._closing = True
        self._download_cancel.set()
        self._stop_live_playback()
        if self.fs_window.active:
            self.fs_window.close_fullscreen()
        STATE.settings.save()
        # Non-blocking unload so clicking X NEVER freezes if a background download/GPU call is active
        ENGINE.unload(blocking=False)
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def _setup_logging() -> Path | None:
    """Log to the console and to logs/app.log in the app folder (rotated, 3 x 2 MB)."""
    from logging.handlers import RotatingFileHandler

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root_logger.addHandler(console)
    log_path: Path | None = None
    for log_dir in (APP_DIR / "logs", Path.home() / ".cache" / "depthpro2-sbs"):
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(log_dir / "app.log", maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
            fh.setFormatter(fmt)
            root_logger.addHandler(fh)
            log_path = log_dir / "app.log"
            break
        except OSError:
            continue
    return log_path


def _install_crash_handlers(app: "DepthPro2SBSApp | None", log_path: Path | None) -> None:
    """Log every uncaught error (main thread, worker threads, Tk callbacks) and tell the user once."""
    crash_log = logging.getLogger("crash")
    shown = {"count": 0}

    def _notify(exc: BaseException) -> None:
        if app is None or shown["count"] >= 3:
            return
        shown["count"] += 1
        where = f"\n\nDetails were saved to:\n{log_path}" if log_path else ""
        msg = f"Something went wrong:\n{type(exc).__name__}: {exc}{where}\n\nThe app will keep running."
        try:
            app.root.after(0, lambda: messagebox.showerror("Depth Pro 2 — 3D Live Theater", msg))
        except Exception:
            pass

    def _sys_hook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        crash_log.error("Uncaught exception", exc_info=(exc_type, exc, tb))
        _notify(exc)

    def _thread_hook(args) -> None:
        if args.exc_type is SystemExit:
            return
        crash_log.error("Uncaught exception in thread %s", getattr(args.thread, "name", "?"),
                        exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        if args.exc_value is not None:
            _notify(args.exc_value)

    def _tk_hook(exc_type, exc, tb) -> None:
        crash_log.error("Error in UI callback", exc_info=(exc_type, exc, tb))
        _notify(exc)

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook
    if app is not None:
        app.root.report_callback_exception = _tk_hook


def launch_desktop_app() -> None:
    log_path = _setup_logging()
    _install_crash_handlers(None, log_path)
    try:
        app = DepthPro2SBSApp()
    except Exception as exc:
        logging.getLogger("crash").exception("App failed to start")
        try:
            r = tk.Tk()
            r.withdraw()
            messagebox.showerror(
                "Depth Pro 2 — 3D Live Theater",
                f"The app could not start:\n{type(exc).__name__}: {exc}\n\nLog: {log_path}",
            )
            r.destroy()
        except Exception:
            pass
        raise SystemExit(1) from exc
    _install_crash_handlers(app, log_path)
    app.run()
