# Depth Pro 2 — 3D Live Theater

**by Riven Phoenix — [www.AlienThink.com](https://www.alienthink.com)**

Watch anything in 3D, live. 3D Live Theater turns any desktop window (YouTube, a Picture-in-Picture
video, a media player, a game) or a webcam into real-time **side-by-side (SBS) 3D** for VR headsets and
AR glasses (**XREAL, VITURE, Rokid, RayNeo, Meta Quest, Apple Vision Pro**). It can also convert video
files into SBS 3D MP4s. Depth comes from Apple's
[Depth Pro 2](https://apple-aiml-research.github.io/ml-depth-pro-2/) (the Max Quality **H** model),
and the stereo views are rendered on the GPU.

<p align="center">
  <img src="docs/images/gui-main.png" alt="Main window: Live 3D Source and 3D Stereo settings" width="380">
  &nbsp;&nbsp;
  <img src="docs/images/gui-settings.png" alt="Main window: Depth Pro 2 engine and FFmpeg encoding settings" width="380">
</p>

## Install (Linux, portable — nothing to set up)

1. From the [latest release](../../releases/latest), download **all** of these into one folder:
   - `DepthPro2-3D-Live-Theater-linux-x86_64.tar.zst.part-00`
   - `DepthPro2-3D-Live-Theater-linux-x86_64.tar.zst.part-01`
   - `install.sh`
   - `SHA256SUMS`
2. In that folder, run:

   ```bash
   bash install.sh
   ```

   It checks the downloads, extracts the app to `~/DepthPro2-3D-Live-Theater` and adds an app-menu
   shortcut. Use `bash install.sh --dir /path/to/folder` to install somewhere else, or
   `--no-shortcut` to skip the menu entry.

Everything (Python, PyTorch with CUDA 12.8, FFmpeg, the depth model, your rendered videos) lives in
that one folder. Nothing is installed system-wide and no root is needed. Running `install.sh` again
over an existing install updates it and keeps your models, outputs and settings.

### Requirements

- 64-bit Linux desktop (X11, or Wayland with XWayland)
- NVIDIA RTX GPU (20, 30, 40 or 50 series), **driver 570 or newer**, 8 GB VRAM recommended
- About 14 GB of free disk space
- `zstd` for the installer (`sudo apt install zstd` if it's missing)

## How to run

- **From the app menu:** open **Depth Pro 2 — 3D Live Theater**.
- **From a terminal:**

  ```bash
  ~/DepthPro2-3D-Live-Theater/launch.sh
  ```

  Running it from a terminal also shows the app's messages, which helps when troubleshooting.
- **Optional browser UI:** `~/DepthPro2-3D-Live-Theater/launch.sh --gradio`

On first launch the app offers to download the depth model (3.4 GB) into the install folder's
`models/`. If you skip it, use **Download Model** in section 3 later.

## How to use

1. **Section 1 — Live 3D Source:**
   - **Window / Cam:** choose the window or webcam to stream (click **↻ Refresh** if a new window
     doesn't show up).
   - **Video File:** click **Select Video...** to load a video.
2. Click **Live Fullscreen (Esc to exit)**. A short popup explains the keyboard first.
3. For video files, **Start SBS Video Render** saves a 3D MP4 to the outputs folder (**Outputs Folder**
   at the top opens it). **Play Output (Fullscreen)** plays the selected render.

Settings that only affect MP4 renders (depth resolution, temporal settings, FFmpeg encoding) are
greyed out in Window / Cam mode.

### Keys in fullscreen

Fullscreen shows this list for a few seconds when it opens. Press **H** to show or hide it any time.

<p align="center">
  <img src="docs/images/fullscreen-shortcuts.png" alt="Fullscreen keyboard shortcut panel, shown in both eyes" width="760">
</p>

| Key | Action |
|---|---|
| `Esc` / `F11` | Exit fullscreen |
| `↑` / `↓` | 3D strength |
| `[` / `]` | Pop-out (convergence) |
| `,` / `.` | Depth curve (gamma) |
| `-` / `=` | Max disparity cap |
| `Q W E R T Y` | Live depth size (384 – 960 px) |
| `A` | Aspect: Fit / Fill / Half-SBS |
| `V` | View: SBS / Anaglyph / Depth / Original |
| `I` | Live info HUD |
| `H` | Show / hide the shortcut list |
| `P` / `Space` | Play / pause (video files only) |
| `F10` | Send your keyboard to the streamed window; press again to take it back |

After pressing **F10**, keys go to the streamed window (to play, pause, seek or play a game), so the
3D shortcuts above pause until you press **F10** again.

### Performance toggles

These work in live fullscreen and show their state on screen when pressed.

| Key | Feature | Default | What it does |
|---|---|---|---|
| `F8` | Fast grab | **On** | Captures the streamed window through X11 shared memory (MIT-SHM) instead of copying it over the X connection. A full 1920×1080 grab takes about 6.6 ms. |
| `F9` | Fast display | **On** | Draws each 3D frame straight into the fullscreen window through shared memory, skipping Tk's image conversion. |
| `F7` | CUDA graphs | Off | Records the depth model's GPU work once and replays it each frame, cutting CPU launch overhead. Output is identical; the gain depends on your GPU and CPU (on an RTX 2060 SUPER it runs the same speed either way). |

## Troubleshooting

- **Logs:** `app/logs/app.log` and `app/logs/launcher.log` in the install folder. Unexpected errors are
  logged there and shown in a dialog; the app keeps running.
- **Very slow, or "CPU" in the info HUD:** update your NVIDIA driver to 570 or newer.
- **Render uses libx264 instead of NVENC:** the app checks whether NVENC works on your system and
  falls back to the CPU encoder automatically if it doesn't.
- **Uninstall:** run `uninstall.sh` in the install folder. It removes the menu shortcut, then asks
  before deleting the folder.

## Building the portable release

```bash
packaging/build_portable.sh
```

The build is self-contained: it creates its Python env, package caches and output only in `build/`
and `dist/`, and never touches your own conda envs, `~/.condarc` or pip settings. It also scrubs
build-machine paths from the bundle and stops if any remain. The release files land in
`dist/release/`. See `packaging/` for the launcher, installer and pinned requirements.

## Running from source (developers)

Use a Python 3.11 env with the packages in `packaging/requirements-portable.txt`, this repo installed
(`pip install -e .`), and FFmpeg on your PATH:

```bash
python run.py            # desktop app
python app.py            # optional browser UI (Gradio)
```

## Code layout

- `run.py` — desktop entry point; `app.py` — optional Gradio browser UI
- `modules/ui.py` — main window, borderless fullscreen view, shortcut panel
- `modules/window_capture.py` — live X11 window (XComposite / MIT-SHM) and webcam capture
- `modules/xshm.py` — MIT-SHM fast grab (F8) and fast display (F9)
- `modules/state.py` — settings (saved to `settings.json`) and runtime state
- `sbs_stereo.py` — GPU stereo rendering and hole filling
- `video_pipeline.py` — Depth Pro 2 inference and FFmpeg encoding (NVENC with libx264 fallback)
- `fast_depthpro2.py` — FP16 Triton fast path for real-time depth, CUDA graphs (F7)
- `packaging/` — portable build script, launcher, installer, uninstaller
- `src/depth_pro_2/` — Apple's Depth Pro 2 library (upstream)

## Credits and licenses

Depth Pro 2 is by Apple; see `LICENSE` and `LICENSE_MODEL`. The model weights are downloaded from
Apple on first launch and are covered by `LICENSE_MODEL`, which permits non-commercial research use.
