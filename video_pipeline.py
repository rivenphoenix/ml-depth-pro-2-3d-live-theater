"""Streaming Depth Pro 2 + FFmpeg video-to-SBS 3D processing pipeline."""

from __future__ import annotations

import gc
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import av
import numpy as np
import torch
from PIL import Image

from depth_pro_2 import PRESETS, create_model_and_transforms, upright
from sbs_stereo import (
    SBSFormat,
    StereoConfig,
    TemporalDepthNormalizer,
    colorize_inverse_depth,
    compose_stereo_output,
    output_dimensions,
    render_stereo_pair,
)

LOGGER = logging.getLogger(__name__)

PrecisionName = Literal["auto", "fp16", "bf16", "fp32"]
VideoModeName = Literal["buffered", "unbuffered"]
EncoderName = Literal["libx264", "h264_nvenc"]

# The app only uses Depth Pro 2 H (Max Quality).
MODEL_NAME = "depthpro2-h"


def find_tool(name: str) -> str | None:
    """Locate ffmpeg / ffplay: $SBS_<NAME> override, then the active Python env, then PATH."""
    override = os.environ.get(f"SBS_{name.upper()}")
    if override and os.path.isfile(override) and os.access(override, os.X_OK):
        return override
    exe_names = (f"{name}.exe", name) if os.name == "nt" else (name,)
    for subdir in ("bin", os.path.join("Library", "bin"), "Scripts"):
        for exe in exe_names:
            bundled = Path(sys.prefix) / subdir / exe
            if bundled.is_file() and os.access(bundled, os.X_OK):
                return str(bundled)
    return shutil.which(name)


def require_ffmpeg() -> str:
    path = find_tool("ffmpeg")
    if not path:
        raise RuntimeError(
            "FFmpeg was not found in your environment or PATH. "
            "Install it with 'conda install -c conda-forge ffmpeg' (Linux/Windows) "
            "or 'sudo apt install ffmpeg' (Zorin OS / Ubuntu)."
        )
    return path


_NVENC_OK: bool | None = None


def nvenc_available() -> bool:
    """True if this FFmpeg + GPU driver can actually encode H.264 with NVENC (checked once)."""
    global _NVENC_OK
    if _NVENC_OK is not None:
        return _NVENC_OK
    ok = False
    ff = find_tool("ffmpeg")
    if ff and torch.cuda.is_available():
        try:
            res = subprocess.run(
                [ff, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1",
                 "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
            ok = res.returncode == 0
        except Exception:
            ok = False
    _NVENC_OK = ok
    if not ok:
        LOGGER.info("NVENC H.264 encoding unavailable here; renders will use libx264.")
    return ok

FORMAT_SUFFIX: dict[SBSFormat, str] = {
    "full_sbs": "_FullSBS_LR",
    "half_sbs": "_HalfSBS_LR",
    "cross_eye_sbs": "_CrossEyeSBS_RL",
    "top_bottom": "_TopBottom_TB",
    "anaglyph": "_Anaglyph",
}


@dataclass
class DepthConfig:
    """Configuration for Apple Depth Pro 2 inference."""

    model_name: str = MODEL_NAME
    precision: PrecisionName = "fp16"
    mode: VideoModeName = "buffered"
    window: int = 4
    overlap: int = 1
    # Max long-edge resolution passed to Depth Pro 2 (0 = full native resolution).
    # Depth map is always upsampled back to native video resolution for crisp SBS output.
    inference_max_dim: int = 0


@dataclass
class OutputConfig:
    """Configuration for FFmpeg SBS video encoding and clip selection."""

    encoder: EncoderName = "libx264"
    crf: int = 18
    preset: str = "fast"
    frame_skip: int = 1
    start_sec: float = 0.0
    max_duration_sec: float = 0.0  # 0.0 = full video
    keep_audio: bool = True
    save_depth_video: bool = False


@dataclass
class VideoInfo:
    """Probed metadata for an input video file."""

    path: str
    width: int
    height: int
    fps: float
    duration: float
    frame_count: int
    has_audio: bool


@dataclass
class PreviewResult:
    """Result from single-frame SBS preview."""

    original_image: np.ndarray
    sbs_image: np.ndarray
    anaglyph_image: np.ndarray
    depth_image: np.ndarray
    summary: str


@dataclass
class ConvertResult:
    """Result from full video SBS conversion."""

    output_video: str
    depth_video: str | None
    frames_processed: int
    elapsed_sec: float
    avg_fps: float
    cancelled: bool
    summary: str


def resolve_device_and_precision(precision: PrecisionName) -> tuple[torch.device, torch.dtype, str]:
    """Select optimal device and autocast precision (uses fp16 on Turing/RTX 20xx GPUs)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        major, minor = torch.cuda.get_device_capability(device)
        gpu_name = torch.cuda.get_device_name(device)
        if precision == "auto":
            # Native fast BF16 requires Ampere (sm_80+); Turing (sm_75, e.g. RTX 2060) uses FP16 Tensor Cores
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        elif precision == "bf16":
            dtype = torch.bfloat16
        elif precision == "fp16":
            dtype = torch.float16
        else:
            dtype = torch.float32
        return device, dtype, f"{gpu_name} (CUDA sm_{major}{minor}, {str(dtype).split('.')[-1]})"

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.float32 if precision == "fp32" else (
            torch.float16 if precision == "fp16" else torch.bfloat16
        )
        return device, dtype, f"Apple MPS ({str(dtype).split('.')[-1]})"

    return torch.device("cpu"), torch.float32, "CPU (float32)"


def _download_uri_if_needed(
    uri: str | None,
    label: str,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Download a Depth Pro 2 checkpoint URL into torch hub cache with live progress & cancel support.

    Runs BEFORE allocating model parameters on GPU or holding ENGINE._lock so the UI stays
    100% responsive and never deadlocks if the user cancels or closes the app.
    """
    if not uri or not str(uri).startswith(("http://", "https://")):
        return
    name = str(uri).rsplit("/", 1)[-1]
    local = Path("./checkpoints") / name
    if local.exists():
        return
    cached = Path(torch.hub.get_dir()) / "checkpoints" / name
    if cached.exists():
        return

    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cached.with_suffix(cached.suffix + f".part.{os.getpid()}")
    try:
        req = urllib.request.Request(str(uri), headers={"User-Agent": "DepthPro2-SBS-Studio"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            t0 = time.monotonic()
            last_report = 0.0
            with open(tmp_path, "wb") as f:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError(f"Cancelled downloading {label}.")
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    if progress_cb is not None and (now - last_report >= 0.2 or (total and done >= total)):
                        last_report = now
                        mb_done = done / (1024 * 1024)
                        mb_tot = total / (1024 * 1024) if total else 0.0
                        speed = mb_done / max(0.1, now - t0)
                        frac = min(1.0, done / total) if total > 0 else 0.0
                        if total > 0:
                            msg = f"Downloading {label}: {frac*100:.0f}% ({mb_done:.0f}/{mb_tot:.0f} MB, {speed:.1f} MB/s)"
                        else:
                            msg = f"Downloading {label}: {mb_done:.0f} MB ({speed:.1f} MB/s)"
                        progress_cb(frac, msg)
        tmp_path.replace(cached)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _is_uri_cached(uri: str | None) -> bool:
    if not uri or not str(uri).startswith(("http://", "https://")):
        return True
    name = str(uri).rsplit("/", 1)[-1]
    if (Path("./checkpoints") / name).exists():
        return True
    return (Path(torch.hub.get_dir()) / "checkpoints" / name).exists()


def is_model_downloaded(model_name: str) -> bool:
    """Return True if ``model_name`` and its shared FOV checkpoint are cached locally."""
    if model_name not in PRESETS:
        return False
    cfg = PRESETS[model_name]
    return _is_uri_cached(cfg.fov_checkpoint_uri) and _is_uri_cached(cfg.checkpoint_uri)


def ensure_model_downloaded(
    model_name: str,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Ensure weights for ``model_name`` (+ FOV head) are cached locally before GPU loading."""
    if model_name not in PRESETS:
        raise ValueError(f"Unknown model {model_name!r}; expected one of {list(PRESETS)}")
    cfg = PRESETS[model_name]
    _download_uri_if_needed(cfg.fov_checkpoint_uri, "FOV estimator", progress_cb, cancel_event)
    _download_uri_if_needed(cfg.checkpoint_uri, model_name, progress_cb, cancel_event)


def download_all_models(
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[str]:
    """Download the Depth Pro 2 H model (+ shared FOV head) into the local cache."""
    if is_model_downloaded(MODEL_NAME):
        if progress_cb:
            progress_cb(1.0, "Depth Pro 2 H model is already cached locally.")
        return []
    ensure_model_downloaded(MODEL_NAME, progress_cb=progress_cb, cancel_event=cancel_event)
    if progress_cb:
        progress_cb(1.0, "Depth Pro 2 H model downloaded and cached.")
    return [MODEL_NAME]


class DepthPro2Engine:
    """Caches one loaded Depth Pro 2 model on GPU/CPU to avoid repeated reloads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._transform = None
        self._loaded_key: tuple[str, torch.dtype, str] | None = None
        self.device_label: str = ""

    def load(
        self,
        model_name: str,
        precision: PrecisionName = "fp16",
        download_cb: Callable[[float, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ):
        if model_name not in PRESETS:
            raise ValueError(f"Unknown model {model_name!r}; expected one of {list(PRESETS)}")

        device, dtype, label = resolve_device_and_precision(precision)
        key = (model_name, dtype, str(device))

        # Fast-path: already loaded
        if self._loaded_key == key and self._model is not None:
            return self._model, self._transform, label

        # Download weights BEFORE acquiring _lock or allocating GPU VRAM!
        ensure_model_downloaded(model_name, progress_cb=download_cb, cancel_event=cancel_event)

        with self._lock:
            if self._loaded_key == key and self._model is not None:
                return self._model, self._transform, label

            # Release previous model before loading a new one (important on 8 GB VRAM GPUs)
            if self._model is not None:
                LOGGER.info("Unloading previous Depth Pro 2 model %s", self._loaded_key)
                del self._model
                self._model = None
                self._transform = None
                self._loaded_key = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            LOGGER.info("Loading %s on %s ...", model_name, label)
            model, transform = create_model_and_transforms(
                model_name, device=device, precision=dtype
            )
            if dtype == torch.float16 and device.type == "cuda":
                try:
                    from fast_depthpro2 import optimize_depthpro2_inplace

                    if optimize_depthpro2_inplace(model):
                        label = f"{label} [Triton FP16]"
                except Exception as exc:
                    LOGGER.warning("Fast Triton FP16 acceleration unavailable: %s", exc)
            self._model = model
            self._transform = transform
            self._loaded_key = key
            self.device_label = label
            return self._model, self._transform, label

    def unload(self, blocking: bool = True) -> None:
        acquired = self._lock.acquire(blocking=blocking)
        if not acquired:
            return
        try:
            if self._model is not None:
                del self._model
                self._model = None
                self._transform = None
                self._loaded_key = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            self._lock.release()


# Global reusable engine instance for the Gradio app
ENGINE = DepthPro2Engine()


def probe_video(video_path: str | Path) -> VideoInfo:
    """Inspect video dimensions (accounting for rotation), fps, duration, frame count, and audio."""
    path_str = str(video_path)
    with av.open(path_str) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {path_str}")
        vstream = container.streams.video[0]
        has_audio = len(container.streams.audio) > 0

        rate = vstream.average_rate or vstream.guessed_rate
        fps = float(rate) if rate else 30.0

        # Decode first frame with upright() to get exact post-rotation width & height
        width, height = vstream.width, vstream.height
        for frame in container.decode(video=0):
            rgb = upright(frame)
            height, width = rgb.shape[:2]
            break

        if vstream.duration is not None and vstream.time_base is not None:
            duration = float(vstream.duration * vstream.time_base)
        elif container.duration is not None:
            duration = float(container.duration / av.time_base)
        else:
            duration = 0.0

        frame_count = int(vstream.frames) if vstream.frames else 0
        if frame_count <= 0 and duration > 0:
            frame_count = max(1, int(round(duration * fps)))

    return VideoInfo(
        path=path_str,
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        frame_count=frame_count,
        has_audio=has_audio,
    )


def _resize_for_inference(rgb_u8: np.ndarray, max_dim: int) -> np.ndarray:
    """Optionally downscale RGB frame for Depth Pro 2 inference while keeping aspect ratio."""
    if max_dim <= 0:
        return rgb_u8
    h, w = rgb_u8.shape[:2]
    long_side = max(h, w)
    if long_side <= max_dim:
        return rgb_u8
    scale = max_dim / float(long_side)
    new_w = max(32, int(round(w * scale)) // 2 * 2)
    new_h = max(32, int(round(h * scale)) // 2 * 2)
    return np.array(Image.fromarray(rgb_u8).resize((new_w, new_h), Image.Resampling.BILINEAR), copy=True)


def extract_frame_at_time(video_path: str | Path, timestamp_sec: float) -> tuple[np.ndarray, float]:
    """Decode and return the upright RGB frame closest to ``timestamp_sec``."""
    timestamp_sec = max(0.0, float(timestamp_sec))
    with av.open(str(video_path)) as container:
        vstream = container.streams.video[0]
        if timestamp_sec > 0.0 and vstream.time_base is not None:
            seek_ts = int(timestamp_sec / float(vstream.time_base))
            try:
                container.seek(seek_ts, stream=vstream, backward=True, any_frame=False)
            except av.AVError:
                pass

        chosen = None
        chosen_t = 0.0
        for frame in container.decode(video=0):
            t = float(frame.pts * vstream.time_base) if (frame.pts is not None and vstream.time_base) else 0.0
            chosen = frame
            chosen_t = t
            if t >= timestamp_sec - 1e-3:
                break

        if chosen is None:
            raise RuntimeError(f"Could not decode any frame from {video_path}")
        return upright(chosen), chosen_t


def _format_depth_stats(
    inv_depth: torch.Tensor,
    depth: torch.Tensor | None,
    f_px: torch.Tensor | None,
) -> str:
    parts = []
    if f_px is not None:
        parts.append(f"Focal length: {float(f_px.item()):.1f} px")
    if depth is not None:
        sample = depth.reshape(-1)[:: max(1, depth.numel() // 50000)]
        finite = sample[torch.isfinite(sample) & (sample > 0) & (sample < 1e4)]
        if finite.numel() > 10:
            q = torch.quantile(
                finite.float(),
                torch.tensor([0.05, 0.50, 0.95], device=finite.device),
            )
            parts.append(
                f"Depth (5%/50%/95%): {q[0].item():.2f}m / {q[1].item():.2f}m / {q[2].item():.2f}m"
            )
    return " | ".join(parts)


@torch.no_grad()
def preview_sbs_frame(
    video_path: str | Path,
    timestamp_sec: float,
    depth_cfg: DepthConfig,
    stereo_cfg: StereoConfig,
) -> PreviewResult:
    """Run Depth Pro 2 + stereo DIBR on a single video frame for fast interactive tuning."""
    t0 = time.perf_counter()
    rgb_u8, actual_t = extract_frame_at_time(video_path, timestamp_sec)
    h, w = rgb_u8.shape[:2]

    model, transform, device_label = ENGINE.load(depth_cfg.model_name, depth_cfg.precision)
    rgb_infer = _resize_for_inference(rgb_u8, depth_cfg.inference_max_dim)
    infer_h, infer_w = rgb_infer.shape[:2]

    t_depth0 = time.perf_counter()
    pred = model.infer(transform(rgb_infer))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_depth = (time.perf_counter() - t_depth0) * 1000.0

    inv_depth = pred["inverse_depth"]
    depth = pred["depth"]
    f_px = pred["focallength_px"]
    # Scale focal length back to native width for display if inference was downscaled
    if f_px is not None and infer_w != w:
        f_px_native = f_px * (w / float(infer_w))
    else:
        f_px_native = f_px

    t_sbs0 = time.perf_counter()
    normalizer = TemporalDepthNormalizer(ema_alpha=0.0)
    left, right = render_stereo_pair(rgb_u8, inv_depth, stereo_cfg, normalizer=normalizer)
    sbs_img = compose_stereo_output(left, right, stereo_cfg.sbs_format)
    anaglyph_img = compose_stereo_output(left, right, "anaglyph")
    depth_img = colorize_inverse_depth(inv_depth)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_sbs = (time.perf_counter() - t_sbs0) * 1000.0

    # Clean up preview tensors
    del pred, left, right
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_h, out_w = sbs_img.shape[:2]
    stats = _format_depth_stats(inv_depth, depth, f_px_native)
    total_ms = (time.perf_counter() - t0) * 1000.0
    summary = (
        f"Frame @ {actual_t:.2f}s | Input: {w}×{h} (depth @ {infer_w}×{infer_h}) -> "
        f"Output: {out_w}×{out_h} ({stereo_cfg.sbs_format}) | "
        f"Device: {device_label} | "
        f"Depth: {t_depth:.0f}ms, Stereo: {t_sbs:.0f}ms (Total {total_ms:.0f}ms)"
    )
    if stats:
        summary += f"\n{stats}"

    return PreviewResult(
        original_image=rgb_u8,
        sbs_image=sbs_img,
        anaglyph_image=anaglyph_img,
        depth_image=depth_img,
        summary=summary,
    )


def _start_ffmpeg_writer(
    output_path: Path,
    out_w: int,
    out_h: int,
    out_fps: float,
    encoder: EncoderName,
    crf: int,
    preset: str,
    audio_source: str | None = None,
    start_sec: float = 0.0,
) -> tuple[subprocess.Popen, tempfile.SpooledTemporaryFile]:
    """Launch FFmpeg accepting raw RGB24 frames on stdin and optionally muxing audio."""
    cmd = [
        require_ffmpeg(),
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{out_fps:.6f}",
        "-i",
        "pipe:0",
    ]

    if audio_source is not None:
        if start_sec > 0.0:
            cmd.extend(["-ss", f"{start_sec:.6f}"])
        cmd.extend(["-i", audio_source, "-map", "0:v:0", "-map", "1:a:0?"])
    else:
        cmd.extend(["-map", "0:v:0"])

    if encoder == "h264_nvenc":
        cmd.extend([
            "-c:v", "h264_nvenc",
            "-preset", "p4",
            "-rc", "vbr",
            "-cq", str(int(crf)),
            "-b:v", "0",
            "-pix_fmt", "yuv420p",
        ])
    else:
        cmd.extend([
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p",
        ])

    if audio_source is not None:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])

    cmd.extend([
        "-movflags", "+faststart",
        "-metadata", "comment=Depth Pro 2 SBS 3D Video",
        str(output_path),
    ])

    stderr_file = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
    )
    return proc, stderr_file


def _finish_ffmpeg_writer(
    proc: subprocess.Popen | None,
    stderr_file: tempfile.SpooledTemporaryFile | None,
    label: str = "FFmpeg",
) -> None:
    if proc is None:
        return
    try:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.flush()
            proc.stdin.close()
        ret = proc.wait()
        err_text = ""
        if stderr_file is not None:
            stderr_file.seek(0)
            err_text = stderr_file.read().decode("utf-8", errors="replace").strip()
            stderr_file.close()
        if ret != 0:
            raise RuntimeError(f"{label} exited with code {ret}: {err_text}")
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        if stderr_file is not None:
            try:
                stderr_file.close()
            except Exception:
                pass
        raise


@torch.no_grad()
def convert_video_to_sbs(
    input_path: str | Path,
    output_dir: str | Path,
    depth_cfg: DepthConfig,
    stereo_cfg: StereoConfig,
    out_cfg: OutputConfig,
    progress_cb: Callable[[int, int, float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    frame_cb: Callable[[np.ndarray], None] | None = None,
) -> ConvertResult:
    """Stream-convert an entire video (or trimmed clip) to a VR-ready SBS MP4 using Depth Pro 2."""
    t_start = time.perf_counter()
    in_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = probe_video(in_path)
    frame_skip = max(1, int(out_cfg.frame_skip))
    start_sec = max(0.0, float(out_cfg.start_sec))
    max_dur = max(0.0, float(out_cfg.max_duration_sec))
    end_sec = (start_sec + max_dur) if max_dur > 0.0 else float("inf")

    if info.duration > 0.0:
        eff_dur = max(0.1, min(info.duration, end_sec) - start_sec)
        est_total = max(1, int(round((eff_dur * info.fps) / frame_skip)))
    else:
        est_total = max(1, (info.frame_count + frame_skip - 1) // frame_skip)

    out_fps = info.fps / float(frame_skip)
    out_w, out_h = output_dimensions(info.width, info.height, stereo_cfg.sbs_format)

    # Build clean unique output filename
    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    suffix = FORMAT_SUFFIX.get(stereo_cfg.sbs_format, "_SBS")
    output_video = out_dir / f"{in_path.stem}{suffix}_{ts_tag}.mp4"
    depth_video = (out_dir / f"{in_path.stem}_Depth_{ts_tag}.mp4") if out_cfg.save_depth_video else None

    if progress_cb:
        progress_cb(0, est_total, 0.0, f"Loading {depth_cfg.model_name}...")

    def _dl_cb(frac: float, msg: str) -> None:
        if progress_cb:
            progress_cb(int(frac * est_total * 0.05), est_total, 0.0, msg)

    model, transform, device_label = ENGINE.load(
        depth_cfg.model_name,
        depth_cfg.precision,
        download_cb=_dl_cb,
        cancel_event=cancel_event,
    )

    # Validate window/overlap constraints for DepthStream
    window = max(1, int(depth_cfg.window))
    overlap = min(max(0, int(depth_cfg.overlap)), max(0, window - 1)) if depth_cfg.mode == "buffered" else 0
    stream = model.stream(window=window, overlap=overlap, mode=depth_cfg.mode)
    normalizer = TemporalDepthNormalizer(ema_alpha=stereo_cfg.range_ema_alpha)

    audio_src = str(in_path) if (out_cfg.keep_audio and info.has_audio) else None
    effective_encoder: EncoderName = out_cfg.encoder
    if effective_encoder == "h264_nvenc" and (out_w > 4096 or out_h > 4096):
        LOGGER.warning(
            "Output %dx%d exceeds H.264 NVENC 4096px limit; falling back to libx264.",
            out_w,
            out_h,
        )
        effective_encoder = "libx264"
    if effective_encoder == "h264_nvenc" and not nvenc_available():
        effective_encoder = "libx264"

    sbs_proc, sbs_err = _start_ffmpeg_writer(
        output_video,
        out_w=out_w,
        out_h=out_h,
        out_fps=out_fps,
        encoder=effective_encoder,
        crf=out_cfg.crf,
        preset=out_cfg.preset,
        audio_source=audio_src,
        start_sec=start_sec,
    )

    depth_proc = None
    depth_err = None
    if depth_video is not None:
        dw = info.width - (info.width % 2)
        dh = info.height - (info.height % 2)
        depth_proc, depth_err = _start_ffmpeg_writer(
            depth_video,
            out_w=dw,
            out_h=dh,
            out_fps=out_fps,
            encoder="libx264",
            crf=20,
            preset="fast",
            audio_source=None,
        )

    raw_queue: deque[np.ndarray] = deque()
    written_frames = 0
    cancelled = False
    last_focal_px: float | None = None
    t_proc_start = time.perf_counter()
    last_frame_cb_t = 0.0

    def emit_predictions(preds: list) -> None:
        nonlocal written_frames, last_focal_px, last_frame_cb_t
        for pred in preds:
            rgb_native = raw_queue.popleft()
            inv_depth = pred["inverse_depth"]
            if pred["focallength_px"] is not None:
                last_focal_px = float(pred["focallength_px"].item())

            left, right = render_stereo_pair(rgb_native, inv_depth, stereo_cfg, normalizer=normalizer)
            sbs_u8 = compose_stereo_output(left, right, stereo_cfg.sbs_format)
            assert sbs_proc.stdin is not None
            sbs_proc.stdin.write(sbs_u8.tobytes())

            if frame_cb is not None:
                now_t = time.perf_counter()
                if written_frames == 0 or (now_t - last_frame_cb_t) >= 0.25:
                    last_frame_cb_t = now_t
                    try:
                        frame_cb(sbs_u8)
                    except Exception:
                        pass

            if depth_proc is not None and depth_proc.stdin is not None:
                d_u8 = colorize_inverse_depth(inv_depth)
                dh_cur, dw_cur = d_u8.shape[:2]
                dw_t = info.width - (info.width % 2)
                dh_t = info.height - (info.height % 2)
                if (dw_cur, dh_cur) != (dw_t, dh_t):
                    d_u8 = np.array(
                        Image.fromarray(d_u8).resize((dw_t, dh_t), Image.Resampling.BILINEAR),
                        copy=True,
                    )
                depth_proc.stdin.write(d_u8.tobytes())

            written_frames += 1
            elapsed = max(1e-3, time.perf_counter() - t_proc_start)
            cur_fps = written_frames / elapsed
            if progress_cb and (written_frames == 1 or written_frames % 2 == 0 or written_frames >= est_total):
                eta = max(0.0, (est_total - written_frames) / max(cur_fps, 1e-3))
                progress_cb(
                    written_frames,
                    max(est_total, written_frames),
                    cur_fps,
                    f"Rendered {written_frames}/{max(est_total, written_frames)} frames "
                    f"({cur_fps:.2f} fps, ETA {eta:.0f}s)",
                )

    try:
        with av.open(str(in_path)) as container:
            vstream = container.streams.video[0]
            if start_sec > 0.0 and vstream.time_base is not None:
                try:
                    container.seek(int(start_sec / float(vstream.time_base)), stream=vstream, backward=True)
                except av.AVError:
                    pass

            kept_idx = 0
            for frame in container.decode(video=0):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                if frame.pts is not None and vstream.time_base is not None:
                    t_sec = float(frame.pts * vstream.time_base)
                    if t_sec < start_sec - 1e-3:
                        continue
                    if t_sec > end_sec + 1e-3:
                        break

                if kept_idx % frame_skip != 0:
                    kept_idx += 1
                    continue
                kept_idx += 1

                rgb_native = upright(frame)
                rgb_infer = _resize_for_inference(rgb_native, depth_cfg.inference_max_dim)
                raw_queue.append(rgb_native)

                preds = stream.step(transform(rgb_infer))
                if preds:
                    emit_predictions(preds)

        # Flush remaining buffered frames from DepthStream
        if raw_queue:
            preds = stream.flush()
            if preds:
                emit_predictions(preds)

    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            sbs_proc.kill()
        except Exception:
            pass
        if depth_proc is not None:
            try:
                depth_proc.kill()
            except Exception:
                pass
        raise RuntimeError(
            "GPU out of memory during Depth Pro 2 inference. "
            "Try reducing Temporal Window (e.g., 4–8), setting Depth Inference Max Resolution "
            "to 1280 (720p) or 960 (540p)."
        ) from exc
    except Exception:
        try:
            sbs_proc.kill()
        except Exception:
            pass
        if depth_proc is not None:
            try:
                depth_proc.kill()
            except Exception:
                pass
        raise

    if written_frames == 0:
        for proc, err_f in ((sbs_proc, sbs_err), (depth_proc, depth_err)):
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait()
                except Exception:
                    pass
            if err_f is not None:
                try:
                    err_f.close()
                except Exception:
                    pass
        for p in (output_video, depth_video):
            if p is not None and p.exists():
                p.unlink(missing_ok=True)
        raise RuntimeError("No frames were rendered (cancelled early or invalid time range).")

    # Close FFmpeg writers cleanly (even when cancelled, saves playable partial SBS video!)
    if progress_cb:
        progress_cb(written_frames, max(est_total, written_frames), 0.0, "Finalizing MP4 with FFmpeg...")

    _finish_ffmpeg_writer(sbs_proc, sbs_err, label="SBS FFmpeg")
    if depth_proc is not None:
        _finish_ffmpeg_writer(depth_proc, depth_err, label="Depth FFmpeg")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed_total = time.perf_counter() - t_start
    avg_fps = written_frames / max(elapsed_total, 1e-3)
    status_word = "Stopped early (partial video saved)" if cancelled else "Completed"
    summary = (
        f"{status_word}: {written_frames} frames -> {out_w}×{out_h} @ {out_fps:.2f} fps "
        f"({stereo_cfg.sbs_format}) in {elapsed_total:.1f}s ({avg_fps:.2f} fps avg)\n"
        f"Model: {depth_cfg.model_name} ({depth_cfg.mode}, w={window}, o={overlap}) | "
        f"Device: {device_label} | Audio: {'Preserved' if audio_src else 'None'}"
    )
    if last_focal_px is not None:
        summary += f" | Est. focal: {last_focal_px:.1f} px"

    return ConvertResult(
        output_video=str(output_video),
        depth_video=str(depth_video) if depth_video is not None else None,
        frames_processed=written_frames,
        elapsed_sec=elapsed_total,
        avg_fps=avg_fps,
        cancelled=cancelled,
        summary=summary,
    )
