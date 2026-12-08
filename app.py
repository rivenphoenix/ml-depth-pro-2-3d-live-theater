#!/usr/bin/env python3
"""Standalone Gradio Web Application: Depth Pro 2 -> 3D SBS Video Maker for VR/AR Glasses.

Converts any 2D video into temporally consistent Side-by-Side (SBS) 3D video using
Apple's Depth Pro 2 metric depth estimation and GPU-accelerated Depth Image-Based Rendering.
Compatible with XREAL, VITURE, Rokid, RayNeo, Meta Quest, Apple Vision Pro, and 3D displays.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import threading
from pathlib import Path

import gradio as gr
import torch

from sbs_stereo import StereoConfig, output_dimensions
from video_pipeline import (
    DepthConfig,
    OutputConfig,
    convert_video_to_sbs,
    preview_sbs_frame,
    probe_video,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("sbs_app")

APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = APP_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Shared cancellation handle for active video conversion
_CANCEL_EVENT = threading.Event()
_JOB_LOCK = threading.Lock()
_JOB_RUNNING = False

FORMAT_CHOICES = [
    ("Full SBS (Left | Right, 2W×H — XREAL / VITURE / Quest / AVP)", "full_sbs"),
    ("Half SBS (Left | Right, W×H — 3D TV / YouTube 3D)", "half_sbs"),
    ("Cross-Eye Full SBS (Right | Left, 2W×H — Free-View)", "cross_eye_sbs"),
    ("Top-Bottom / Over-Under (W×2H)", "top_bottom"),
    ("Red-Cyan Anaglyph (2D Monitor / Red-Cyan Glasses)", "anaglyph"),
]

MODEL_CHOICES = [
    ("Depth Pro 2 H — Max Quality (872M)", "depthpro2-h"),
]

INFER_RES_CHOICES = [
    ("Native Resolution (Sharpest Edges)", 0),
    ("1280px (720p Depth -> Full Native SBS, ~2.5× Faster)", 1280),
    ("960px (540p Depth -> Full Native SBS, Fastest / Low VRAM)", 960),
    ("1920px (1080p Cap for 4K Videos)", 1920),
]

DEPTH_MODE_CHOICES = [
    ("Adaptive (Auto-Balanced 3D for any scene)", "adaptive"),
    ("Metric (True Physical Depth via IPD)", "metric"),
]

FILL_CHOICES = [
    ("Background Mirror (Best — Texture-Preserving GPU)", "mirror"),
    ("Background Stretch (Fast GPU)", "stretch"),
    ("OpenCV Telea Inpaint (CPU, Slower)", "telea"),
]

EDGE_CHOICES = [
    ("Auto-Crop & Fill (Clean Edges, No Border Artifacts)", "crop"),
    ("Edge Fill (Keep 100% Original FOV)", "pad"),
]

WARP_CHOICES = [
    ("Symmetric (Shift Both Eyes ±½ — Smallest Holes)", "symmetric"),
    ("Left Eye Fixed (Original Left, Shift Right Only)", "left_fixed"),
]

ENCODER_CHOICES = [
    ("h264_nvenc (NVIDIA GPU Fast)", "h264_nvenc"),
    ("libx264 (CPU Universal)", "libx264"),
]

CUSTOM_CSS = """
.app-header {
    padding: 16px 20px;
    border-radius: 12px;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0c4a6e 100%);
    color: #f8fafc !important;
    margin-bottom: 12px;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.app-header h1, .app-header p, .app-header code {
    color: #f8fafc !important;
}
.app-header code {
    background: rgba(15, 23, 42, 0.55) !important;
    padding: 2px 6px;
    border-radius: 4px;
}
.hw-badge {
    font-size: 0.9rem;
    opacity: 0.92;
    margin-top: 6px;
}
.status-box textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    font-size: 0.86rem !important;
}
"""


def _hardware_banner() -> str:
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        hw = f"CUDA GPU: `{props.name}` ({vram_gb:.1f} GB VRAM, sm_{props.major}{props.minor})"
    elif torch.backends.mps.is_available():
        hw = "Apple Silicon MPS"
    else:
        hw = "CPU (No CUDA GPU detected)"
    ff_str = "FFmpeg: Ready" if ffmpeg_ok else "FFmpeg: NOT FOUND in PATH"
    return f"**Hardware:** {hw} &nbsp;|&nbsp; **{ff_str}** &nbsp;|&nbsp; **Outputs Folder:** `{OUTPUT_DIR}`"


def _default_encoder() -> str:
    return "h264_nvenc" if torch.cuda.is_available() else "libx264"


def _extract_video_path(video_val) -> str | None:
    if video_val is None:
        return None
    if isinstance(video_val, dict):
        return video_val.get("video") or video_val.get("path") or video_val.get("name")
    return str(video_val) if str(video_val).strip() else None


def _list_saved_outputs() -> list[tuple[str, str]]:
    files = sorted(OUTPUT_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    result = []
    for f in files:
        mb = f.stat().st_size / (1024 * 1024)
        result.append((f"{f.name} ({mb:.1f} MB)", str(f)))
    return result


def on_video_change(video_val, sbs_format: str):
    """Probe uploaded/selected video and update metadata strip & preview timestamp slider."""
    path = _extract_video_path(video_val)
    if not path or not Path(path).exists():
        return (
            "Upload a video to begin.",
            gr.update(maximum=60.0, value=0.0),
        )
    try:
        info = probe_video(path)
        out_w, out_h = output_dimensions(info.width, info.height, sbs_format)  # type: ignore[arg-type]
        audio_lbl = "Stereo/Audio Track" if info.has_audio else "No Audio"
        meta = (
            f"**Input:** `{Path(path).name}` — **{info.width}×{info.height}** @ **{info.fps:.2f} fps** | "
            f"**Duration:** {info.duration:.1f}s (~{info.frame_count} frames) | **{audio_lbl}**  \n"
            f"**Target Output:** **{out_w}×{out_h}** (`{sbs_format}`)"
        )
        max_t = max(0.5, round(info.duration - 0.1, 1)) if info.duration > 0 else 60.0
        default_t = min(2.0, round(max_t * 0.1, 1))
        return meta, gr.update(maximum=max_t, value=default_t)
    except Exception as exc:
        return f"Could not inspect video: {exc}", gr.update(maximum=60.0, value=0.0)



def on_depth_mode_change(depth_mode: str):
    return (
        gr.update(visible=(depth_mode == "adaptive")),
        gr.update(visible=(depth_mode == "metric")),
    )


def on_preview_frame(
    video_val,
    timestamp_sec: float,
    sbs_format: str,
    depth_mode: str,
    stereo_strength_pct: float,
    ipd_mm: float,
    pop_out: float,
    depth_gamma: float,
    max_disparity_pct: float,
    warp_mode: str,
    fill_method: str,
    edge_mode: str,
    model_name: str,
    inference_max_dim: int,
    precision: str,
):
    path = _extract_video_path(video_val)
    if not path or not Path(path).exists():
        raise gr.Error("Please upload a video first.")

    depth_cfg = DepthConfig(
        model_name=model_name,
        precision=precision,  # type: ignore[arg-type]
        inference_max_dim=int(inference_max_dim),
    )
    stereo_cfg = StereoConfig(
        sbs_format=sbs_format,  # type: ignore[arg-type]
        depth_mode=depth_mode,  # type: ignore[arg-type]
        stereo_strength_pct=float(stereo_strength_pct),
        ipd_mm=float(ipd_mm),
        pop_out=float(pop_out),
        depth_gamma=float(depth_gamma),
        max_disparity_pct=float(max_disparity_pct),
        warp_mode=warp_mode,  # type: ignore[arg-type]
        fill_method=fill_method,  # type: ignore[arg-type]
        edge_mode=edge_mode,  # type: ignore[arg-type]
    )

    try:
        res = preview_sbs_frame(path, float(timestamp_sec), depth_cfg, stereo_cfg)
        return res.sbs_image, res.anaglyph_image, res.depth_image, res.summary
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise gr.Error(
            "GPU out of memory on preview. Try setting Depth Inference Resolution to 1280px or 960px."
        ) from exc
    except Exception as exc:
        LOGGER.exception("Preview failed")
        raise gr.Error(f"Preview failed: {exc}") from exc


def on_stop_generation():
    _CANCEL_EVENT.set()
    return "Stop requested — finishing current window and saving playable partial SBS video..."


def on_generate_video(
    video_val,
    sbs_format: str,
    depth_mode: str,
    stereo_strength_pct: float,
    ipd_mm: float,
    pop_out: float,
    depth_gamma: float,
    max_disparity_pct: float,
    warp_mode: str,
    fill_method: str,
    edge_mode: str,
    model_name: str,
    inference_max_dim: int,
    temporal_mode: str,
    window: int,
    overlap: int,
    precision: str,
    encoder: str,
    crf: int,
    frame_skip: int,
    start_sec: float,
    max_duration_sec: float,
    keep_audio: bool,
    save_depth_video: bool,
    progress=gr.Progress(track_tqdm=False),
):
    global _JOB_RUNNING
    path = _extract_video_path(video_val)
    if not path or not Path(path).exists():
        raise gr.Error("Please upload a video first.")

    with _JOB_LOCK:
        if _JOB_RUNNING:
            raise gr.Error("A video conversion is already running. Click 'Stop & Save Partial' first.")
        _JOB_RUNNING = True
        _CANCEL_EVENT.clear()

    depth_cfg = DepthConfig(
        model_name=model_name,
        precision=precision,  # type: ignore[arg-type]
        mode=temporal_mode,  # type: ignore[arg-type]
        window=int(window),
        overlap=int(overlap),
        inference_max_dim=int(inference_max_dim),
    )
    stereo_cfg = StereoConfig(
        sbs_format=sbs_format,  # type: ignore[arg-type]
        depth_mode=depth_mode,  # type: ignore[arg-type]
        stereo_strength_pct=float(stereo_strength_pct),
        ipd_mm=float(ipd_mm),
        pop_out=float(pop_out),
        depth_gamma=float(depth_gamma),
        max_disparity_pct=float(max_disparity_pct),
        warp_mode=warp_mode,  # type: ignore[arg-type]
        fill_method=fill_method,  # type: ignore[arg-type]
        edge_mode=edge_mode,  # type: ignore[arg-type]
    )
    out_cfg = OutputConfig(
        encoder=encoder,  # type: ignore[arg-type]
        crf=int(crf),
        preset="fast",
        frame_skip=int(frame_skip),
        start_sec=float(start_sec),
        max_duration_sec=float(max_duration_sec),
        keep_audio=bool(keep_audio),
        save_depth_video=bool(save_depth_video),
    )

    def _cb(done: int, total: int, _fps: float, msg: str) -> None:
        frac = min(1.0, done / max(1, total))
        progress(frac, desc=msg)

    try:
        progress(0.0, desc=f"Starting Depth Pro 2 ({model_name})...")
        res = convert_video_to_sbs(
            input_path=path,
            output_dir=OUTPUT_DIR,
            depth_cfg=depth_cfg,
            stereo_cfg=stereo_cfg,
            out_cfg=out_cfg,
            progress_cb=_cb,
            cancel_event=_CANCEL_EVENT,
        )
        progress(1.0, desc="Done!")
        saved_choices = _list_saved_outputs()
        return (
            res.output_video,
            res.output_video,
            res.depth_video,
            res.summary,
            gr.update(choices=saved_choices, value=res.output_video),
        )
    except Exception as exc:
        LOGGER.exception("SBS video generation failed")
        raise gr.Error(str(exc)) from exc
    finally:
        with _JOB_LOCK:
            _JOB_RUNNING = False
            _CANCEL_EVENT.clear()


def on_refresh_outputs():
    choices = _list_saved_outputs()
    val = choices[0][1] if choices else None
    return gr.update(choices=choices, value=val)


def on_select_saved(selected_path: str | None):
    if not selected_path or not Path(selected_path).exists():
        return None, None
    return selected_path, selected_path


def build_ui() -> gr.Blocks:
    initial_video = None  # the user uploads a video (no bundled sample)
    init_meta = "Upload a video (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`) to begin."
    init_max_t = 60.0
    init_ts = 0.0

    saved_choices = _list_saved_outputs()

    with gr.Blocks(title="Depth Pro 2 — 3D Live Theater") as demo:
        gr.HTML(
            """
            <div class="app-header">
                <h1 style="margin:0; font-size:1.65rem;">Depth Pro 2 — 3D Live Theater</h1>
                <p style="margin:6px 0 0 0; opacity:0.9;">
                    Temporally consistent monocular metric depth via <strong>Apple Depth Pro 2</strong> +
                    GPU Z-buffered DIBR stereo synthesis (no Gaussian splatting). Ready for
                    <strong>XREAL, VITURE, Rokid, RayNeo, Meta Quest &amp; Apple Vision Pro</strong>.
                </p>
            </div>
            """
        )
        gr.Markdown(_hardware_banner())

        with gr.Row(equal_height=False):
            # ================= LEFT COLUMN: INPUT & SETTINGS =================
            with gr.Column(scale=5):
                with gr.Group():
                    input_video = gr.Video(
                        label="Input 2D Video",
                        value=initial_video,
                        sources=["upload"],
                        height=280,
                    )
                    video_meta = gr.Markdown(init_meta)

                with gr.Accordion("3D Stereo & VR Glasses Settings", open=True):
                    sbs_format = gr.Dropdown(
                        label="Output 3D Format",
                        choices=FORMAT_CHOICES,
                        value="full_sbs",
                    )
                    depth_mode = gr.Radio(
                        label="Depth Scaling Mode",
                        choices=DEPTH_MODE_CHOICES,
                        value="adaptive",
                    )
                    stereo_strength_pct = gr.Slider(
                        label="3D Stereo Strength (% of width max disparity)",
                        info="2.0–3.0% is cinematic & comfortable for VR/AR glasses; higher = stronger 3D pop.",
                        minimum=0.5,
                        maximum=6.0,
                        step=0.1,
                        value=2.5,
                        visible=True,
                    )
                    ipd_mm = gr.Slider(
                        label="Virtual Eye Separation / IPD (mm)",
                        info="Human IPD is ~63–65 mm. Increase for distant landscapes (hyper-stereo).",
                        minimum=15.0,
                        maximum=200.0,
                        step=1.0,
                        value=65.0,
                        visible=False,
                    )
                    pop_out = gr.Slider(
                        label="Convergence / Pop-Out Plane",
                        info="0.0 = All behind screen (deep window) | 0.35 = Balanced cinema | 1.0 = Max pop-out.",
                        minimum=0.0,
                        maximum=1.0,
                        step=0.05,
                        value=0.35,
                    )
                    with gr.Row():
                        fill_method = gr.Dropdown(
                            label="Disocclusion Hole Fill",
                            choices=FILL_CHOICES,
                            value="mirror",
                        )
                        edge_mode = gr.Dropdown(
                            label="Edge Border Handling",
                            choices=EDGE_CHOICES,
                            value="crop",
                        )
                    warp_mode = gr.Radio(
                        label="Stereo Warp Symmetry",
                        choices=WARP_CHOICES,
                        value="symmetric",
                    )
                    with gr.Row():
                        depth_gamma = gr.Slider(
                            label="Depth Curve Gamma",
                            minimum=0.5,
                            maximum=2.0,
                            step=0.05,
                            value=1.0,
                        )
                        max_disparity_pct = gr.Slider(
                            label="Safety Max Disparity Cap (%)",
                            minimum=1.5,
                            maximum=8.0,
                            step=0.1,
                            value=4.5,
                        )

                with gr.Accordion("Depth Pro 2 Model & Temporal Settings", open=False):
                    model_name = gr.Dropdown(
                        label="Depth Pro 2 Model",
                        choices=MODEL_CHOICES,
                        value="depthpro2-h",
                        interactive=False,
                    )
                    inference_max_dim = gr.Dropdown(
                        label="Depth Inference Resolution (SBS output always stays full native res)",
                        choices=INFER_RES_CHOICES,
                        value=0,
                    )
                    with gr.Row():
                        temporal_mode = gr.Dropdown(
                            label="Temporal Video Mode",
                            choices=[
                                ("Buffered (Overlapping Clips — Steadiest)", "buffered"),
                                ("Unbuffered (Causal Stream — Lower Latency)", "unbuffered"),
                            ],
                            value="buffered",
                        )
                        precision = gr.Dropdown(
                            label="Precision",
                            choices=[
                                ("Auto (FP16 on RTX 20xx / BF16 on RTX 30xx+)", "auto"),
                                ("FP16", "fp16"),
                                ("BF16", "bf16"),
                                ("FP32", "fp32"),
                            ],
                            value="fp16",
                        )
                    with gr.Row():
                        window = gr.Slider(
                            label="Temporal Window (frames)",
                            minimum=1,
                            maximum=16,
                            step=1,
                            value=8,
                        )
                        overlap = gr.Slider(
                            label="Clip Overlap (frames)",
                            minimum=0,
                            maximum=8,
                            step=1,
                            value=2,
                        )

                with gr.Accordion("FFmpeg Encoding & Clip Trim Settings", open=False):
                    with gr.Row():
                        encoder = gr.Dropdown(
                            label="Video Encoder",
                            choices=ENCODER_CHOICES,
                            value=_default_encoder(),
                        )
                        crf = gr.Slider(
                            label="Quality (CRF / CQ — lower = sharper)",
                            minimum=14,
                            maximum=28,
                            step=1,
                            value=18,
                        )
                    with gr.Row():
                        start_sec = gr.Number(
                            label="Start Time (sec)",
                            value=0.0,
                            minimum=0.0,
                        )
                        max_duration_sec = gr.Number(
                            label="Max Duration (sec, 0 = Full Video)",
                            value=0.0,
                            minimum=0.0,
                        )
                        frame_skip = gr.Slider(
                            label="Frame Skip (1 = all frames)",
                            minimum=1,
                            maximum=4,
                            step=1,
                            value=1,
                        )
                    with gr.Row():
                        keep_audio = gr.Checkbox(label="Preserve Original Audio", value=True)
                        save_depth_video = gr.Checkbox(
                            label="Also Export Colorized Depth Video",
                            value=False,
                        )

            # ================= RIGHT COLUMN: PREVIEW & EXPORT =================
            with gr.Column(scale=7):
                with gr.Group():
                    gr.Markdown("### 1. Interactive Single-Frame 3D Preview")
                    with gr.Row():
                        preview_ts = gr.Slider(
                            label="Preview Timestamp (seconds)",
                            minimum=0.0,
                            maximum=init_max_t,
                            step=0.1,
                            value=init_ts,
                            scale=4,
                        )
                        preview_btn = gr.Button(
                            "Preview Frame",
                            variant="secondary",
                            scale=1,
                        )
                    with gr.Tabs():
                        with gr.Tab("SBS 3D Output"):
                            preview_sbs_img = gr.Image(
                                label="SBS Stereo Preview",
                                type="numpy",
                                height=320,
                            )
                        with gr.Tab("Red-Cyan Anaglyph (Check 3D on 2D Screen)"):
                            preview_anaglyph_img = gr.Image(
                                label="Red-Cyan Anaglyph Preview (Red = Left Eye, Cyan = Right Eye)",
                                type="numpy",
                                height=320,
                            )
                        with gr.Tab("Depth Pro 2 Depth Map"):
                            preview_depth_img = gr.Image(
                                label="Depth Pro 2 Inverse Depth (Red = Near, Blue = Far)",
                                type="numpy",
                                height=320,
                            )
                    preview_status = gr.Textbox(
                        label="Preview Diagnostics",
                        lines=2,
                        interactive=False,
                        elem_classes=["status-box"],
                    )

                with gr.Group():
                    gr.Markdown("### 2. Convert Full Video to VR SBS MP4")
                    with gr.Row():
                        generate_btn = gr.Button(
                            "Generate 3D SBS Video",
                            variant="primary",
                            scale=3,
                        )
                        stop_btn = gr.Button(
                            "Stop & Save Partial",
                            variant="stop",
                            scale=1,
                        )
                    convert_status = gr.Textbox(
                        label="Conversion Status",
                        lines=3,
                        interactive=False,
                        elem_classes=["status-box"],
                    )
                    output_video_player = gr.Video(
                        label="Generated 3D SBS Video",
                        height=320,
                    )
                    with gr.Row():
                        output_video_file = gr.File(label="Download 3D SBS Video (.mp4)")
                        output_depth_file = gr.File(label="Download Depth Map Video (Optional)")

                with gr.Accordion("Saved SBS Videos Library (outputs/)", open=False):
                    with gr.Row():
                        saved_dropdown = gr.Dropdown(
                            label="Previously Generated Videos",
                            choices=saved_choices,
                            value=saved_choices[0][1] if saved_choices else None,
                            scale=4,
                        )
                        refresh_btn = gr.Button("Refresh", size="sm", scale=1)
                        load_saved_btn = gr.Button("Load into Player", size="sm", scale=1)

        # ================= EVENT WIRING =================
        input_video.change(
            fn=on_video_change,
            inputs=[input_video, sbs_format],
            outputs=[video_meta, preview_ts],
        )
        sbs_format.change(
            fn=on_video_change,
            inputs=[input_video, sbs_format],
            outputs=[video_meta, preview_ts],
        )
        depth_mode.change(
            fn=on_depth_mode_change,
            inputs=[depth_mode],
            outputs=[stereo_strength_pct, ipd_mm],
        )
        preview_btn.click(
            fn=on_preview_frame,
            inputs=[
                input_video,
                preview_ts,
                sbs_format,
                depth_mode,
                stereo_strength_pct,
                ipd_mm,
                pop_out,
                depth_gamma,
                max_disparity_pct,
                warp_mode,
                fill_method,
                edge_mode,
                model_name,
                inference_max_dim,
                precision,
            ],
            outputs=[preview_sbs_img, preview_anaglyph_img, preview_depth_img, preview_status],
        )
        generate_btn.click(
            fn=on_generate_video,
            inputs=[
                input_video,
                sbs_format,
                depth_mode,
                stereo_strength_pct,
                ipd_mm,
                pop_out,
                depth_gamma,
                max_disparity_pct,
                warp_mode,
                fill_method,
                edge_mode,
                model_name,
                inference_max_dim,
                temporal_mode,
                window,
                overlap,
                precision,
                encoder,
                crf,
                frame_skip,
                start_sec,
                max_duration_sec,
                keep_audio,
                save_depth_video,
            ],
            outputs=[
                output_video_player,
                output_video_file,
                output_depth_file,
                convert_status,
                saved_dropdown,
            ],
        )
        # queue=False so Stop executes immediately even while conversion is running
        stop_btn.click(
            fn=on_stop_generation,
            inputs=[],
            outputs=[convert_status],
            queue=False,
        )
        refresh_btn.click(
            fn=on_refresh_outputs,
            inputs=[],
            outputs=[saved_dropdown],
            queue=False,
        )
        load_saved_btn.click(
            fn=on_select_saved,
            inputs=[saved_dropdown],
            outputs=[output_video_player, output_video_file],
            queue=False,
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Depth Pro 2 — 3D SBS Video Maker (Gradio)")
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (use 0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=7860, help="Port number (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--inbrowser", action="store_true", help="Automatically open in default browser")
    args = parser.parse_args()

    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=args.inbrowser,
        allowed_paths=[str(APP_DIR), str(OUTPUT_DIR)],
        theme=gr.themes.Soft(primary_hue="sky", secondary_hue="slate"),
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
