# Depth Pro 2 — 3D Live Theater

**by Riven Phoenix — [www.AlienThink.com](https://www.alienthink.com)**

Watch anything in 3D, live. 3D Live Theater turns any desktop window (YouTube, a Picture-in-Picture
video, a media player, a game) or a webcam into real-time **side-by-side (SBS) 3D** for VR headsets and
AR glasses (**XREAL, VITURE, Rokid, RayNeo, Meta Quest, Apple Vision Pro**). It can also convert video
files into SBS 3D MP4s. Depth comes from Apple's
[Depth Pro 2](https://apple-aiml-research.github.io/ml-depth-pro-2/) (the Max Quality **H** model),
and the stereo views are rendered on the GPU.



https://github.com/user-attachments/assets/88145af1-2ef2-4380-9e2a-d74fedafd7f6



<p align="center">
  <img src="docs/images/gui-main.png" alt="Main window: Live 3D Source and 3D Stereo settings" width="380">
  &nbsp;&nbsp;
  <img src="docs/images/gui-settings.png" alt="Main window: Depth Pro 2 engine and FFmpeg encoding settings" width="380">
</p>

## Requirements

- **Operating System:** Zorin OS (or any 64-bit Ubuntu/Debian Linux desktop) **or** Windows 10 / 11 (64-bit)
- **GPU:** NVIDIA RTX GPU (20, 30, 40, or 50 series), **8 GB VRAM recommended**
- **NVIDIA Driver:** **570 or newer** (for CUDA 12.8; drivers 550–569 can use CUDA 12.6 — noted below)
- **Python:** **Python 3.11** inside its own isolated Miniconda environment (`sbs-depthpro2`)
- **Disk Space:** About 12–14 GB free (conda environment + PyTorch CUDA + the 3.4 GB Depth Pro 2 H model)

---

## Install on Zorin OS (Linux)

> **Tip for Zorin OS:** For best window-streaming compatibility and X11 Fast Grab / Fast Display (`F8`/`F9`),
> use an **X11 session** (on the Zorin OS login screen, click your username, click the gear icon at the
> bottom-right, and choose **Zorin Desktop on Xorg**).

### Step 1 — Check your NVIDIA driver

Open a terminal (`Ctrl + Alt + T`) and run:

```bash
nvidia-smi
```

Confirm your NVIDIA RTX GPU appears and check **Driver Version** at the top right (570+ recommended;
you can update it in Zorin OS under **Software & Updates → Additional Drivers**).

### Step 2 — Install Git, FFmpeg, and helper tools

```bash
sudo apt update
sudo apt install -y git ffmpeg xdotool curl
```

### Step 3 — Install Miniconda

If `conda --version` already prints a version number, skip to **Step 4**. Otherwise run:

```bash
mkdir -p ~/miniconda3
curl -L https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh
~/miniconda3/bin/conda init bash
```

**Close and reopen your terminal** (or run `source ~/.bashrc`), then verify:

```bash
conda --version
```

### Step 4 — Clone this repository

```bash
cd ~
git clone https://github.com/rivenphoenix/ml-depth-pro-2-3d-live-theater.git
cd ml-depth-pro-2-3d-live-theater
```

### Step 5 — Create a dedicated Python 3.11 environment

```bash
conda create -n sbs-depthpro2 python=3.11 -y
conda activate sbs-depthpro2
```

Check that your terminal prompt now starts with `(sbs-depthpro2)` and confirm Python 3.11 is active:

```bash
python --version
```

*(If newer Miniconda prompts about Anaconda channel Terms of Service, see the Troubleshooting section below.)*

### Step 6 — Install PyTorch with CUDA (GPU support) first

> **Important:** Install PyTorch from the CUDA wheel index **before** installing the rest of the packages so
> GPU acceleration is enabled.

```bash
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

*(If your NVIDIA driver is 550–569 instead of 570+, replace `cu128` with `cu126`.)*

### Step 7 — Install Depth Pro 2 and the app dependencies

Make sure you are still inside `~/ml-depth-pro-2-3d-live-theater` with `(sbs-depthpro2)` active:

```bash
pip install -e .
pip install -r requirements.txt
```

### Step 8 — Verify GPU and FFmpeg

```bash
python -c "import torch, cv2, av, customtkinter; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
ffmpeg -version | head -n 1
```

You should see `CUDA: True` and your NVIDIA GPU name.

### Step 9 — Launch the app

```bash
python run.py
```

Next time you want to run it, you can either run `./run.sh` directly from the project folder (it finds the
`sbs-depthpro2` environment automatically):

```bash
~/ml-depth-pro-2-3d-live-theater/run.sh
```

Or activate the environment manually:

```bash
conda activate sbs-depthpro2
cd ~/ml-depth-pro-2-3d-live-theater
python run.py
```

- **Optional browser UI:** `./run.sh --gradio` (or `python app.py`)

---

## Install on Windows 10 / 11

### Step 1 — Check your NVIDIA driver

Install or update your NVIDIA Game Ready / Studio driver (**570 or newer** recommended) from
[nvidia.com/drivers](https://www.nvidia.com/Download/index.aspx). You can verify in Command Prompt by running
`nvidia-smi`.

### Step 2 — Install Miniconda

1. Download the **Windows 64-bit** Miniconda installer:
   [Miniconda3-latest-Windows-x86_64.exe](https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe)
   (from the [official Miniconda install page](https://www.anaconda.com/docs/getting-started/miniconda/install#windows-installation)).
2. Run the installer and keep the default options (**Just Me**, default folder `C:\Users\<YourName>\miniconda3`).
3. Open the **Start Menu** and launch **Anaconda Prompt (Miniconda3)**.
   Run **all** of the steps below inside **Anaconda Prompt (Miniconda3)**.

### Step 3 — Download this repository

- **Option A — Using Git** (if you have [Git for Windows](https://git-scm.com/download/win)):

  ```bat
  cd %USERPROFILE%
  git clone https://github.com/rivenphoenix/ml-depth-pro-2-3d-live-theater.git
  cd ml-depth-pro-2-3d-live-theater
  ```

- **Option B — Without Git (ZIP download):**
  1. At the top of this GitHub page, click **Code → Download ZIP**.
  2. Extract the ZIP so the files are in `C:\Users\<YourName>\ml-depth-pro-2-3d-live-theater`
     (the folder containing `run.py`).
  3. In **Anaconda Prompt**, switch to that folder:

     ```bat
     cd %USERPROFILE%\ml-depth-pro-2-3d-live-theater
     ```

### Step 4 — Create a dedicated Python 3.11 environment

```bat
conda create -n sbs-depthpro2 python=3.11 -y
conda activate sbs-depthpro2
```

Check that your prompt now starts with `(sbs-depthpro2)` and confirm Python 3.11 is active:

```bat
python --version
```

### Step 5 — Install FFmpeg inside the environment

```bat
conda install -c conda-forge ffmpeg -y
```

Installing FFmpeg inside the conda environment puts `ffmpeg.exe` right where the app expects it — no manual
Windows PATH edits needed.

### Step 6 — Install PyTorch with CUDA (GPU support) first

> **Important:** Run this **before** `pip install -e .`. On Windows, plain `pip install torch` installs the
> CPU-only build, which is far too slow for live 3D.

```bat
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

*(If your NVIDIA driver is 550–569 instead of 570+, replace `cu128` with `cu126`.)*

### Step 7 — Install Depth Pro 2 and the app dependencies

Make sure you are still in the `ml-depth-pro-2-3d-live-theater` folder with `(sbs-depthpro2)` active:

```bat
pip install -e .
pip install -r requirements.txt
```

### Step 8 — Verify GPU and FFmpeg

```bat
python -c "import torch, cv2, av, customtkinter; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
ffmpeg -version
```

You should see `CUDA: True` and your NVIDIA GPU name.

### Step 9 — Launch the app

```bat
python run.py
```

Next time you want to run it, you can simply **double-click `run.bat`** inside the
`ml-depth-pro-2-3d-live-theater` folder (it finds your `sbs-depthpro2` Miniconda environment automatically),
or run it from **Anaconda Prompt**:

```bat
conda activate sbs-depthpro2
cd %USERPROFILE%\ml-depth-pro-2-3d-live-theater
python run.py
```

- **Optional browser UI:** `run.bat --gradio` (or `python app.py`)

---

## First launch & downloading the depth model

On first launch, the app offers to download Apple's **Depth Pro 2 H** model weights (~3.4 GB) automatically.
If you prefer to download the model from the terminal before opening the UI, run (with `sbs-depthpro2` active):

```bash
python run.py --download-models
```

If you skip the prompt on first launch, you can click **Download Model** in section 3 anytime later.

---

## How to use

1. **Section 1 — Live 3D Source:**
   - **Window / Cam:** choose the window or webcam to stream (click **↻ Refresh** if a newly opened window
     doesn't show up).
   - **Video File:** click **Select Video...** to load a video.
2. **Section 2 — 3D Stereo & VR Glasses:**
   - Starts on **Full SBS (L|R)**, **Adaptive**, **1.7%** 3D strength, **0.35** pop-out, **0.50** gamma, and
     **4.5%** max disparity cap, using **Max Quality (H)** at the **640px** live depth tier.
3. Click **Live Fullscreen (Esc to exit)**. A short popup explains the keyboard shortcuts first.
4. For video files, **Start SBS Video Render** saves a 3D MP4 to the `outputs/` folder (**Outputs Folder**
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
| `Q W E R T Y` | Live depth size (384 – 960 px; starts on `R` = 640 px) |
| `A` | Aspect: Fit / Fill / Half-SBS |
| `V` | View: SBS / Anaglyph / Depth / Original |
| `I` | Live info HUD |
| `H` | Show / hide the shortcut list |
| `P` / `Space` | Play / pause (video files only) |
| `F10` | Send your keyboard to the streamed window; press again to take it back *(Linux X11)* |

After pressing **F10** on Linux X11, keys go to the streamed window (to play, pause, seek, or play a game),
so the 3D shortcuts above pause until you press **F10** again.

### Performance toggles

These work in live fullscreen and show their state on screen when pressed.

| Key | Feature | Default | Platform & what it does |
|---|---|---|---|
| `F8` | Fast grab | **On** | **Linux X11:** captures the streamed window through X11 shared memory (MIT-SHM) instead of copying over the X socket (~6.6 ms at 1080p). Windows uses native Win32 `PrintWindow` capture automatically. |
| `F9` | Fast display | **On** | **Linux X11:** draws each 3D frame straight into the fullscreen window through shared memory, skipping Tk image conversion. Windows falls back to Tk display automatically. |
| `F7` | CUDA graphs | Off | Records the depth model's GPU work once and replays it each frame to reduce CPU launch overhead (when Triton/CUDA graphs are available). |

---

## Troubleshooting

- **`CUDA: False` or very slow ("CPU" in the info HUD):**
  1. Update your NVIDIA driver to **570 or newer** (or use `cu126` if on driver 550–569).
  2. Reinstall PyTorch from the CUDA wheel index inside `sbs-depthpro2`:
     ```bash
     pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
     ```
- **Miniconda asks to accept Terms of Service (`CondaToSNonInteractiveError`):**
  Run these two commands once, then retry `conda create`:
  ```bash
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
  ```
- **FFmpeg not found:**
  Activate `sbs-depthpro2` and run `conda install -c conda-forge ffmpeg -y` (works on both Windows and Linux),
  or `sudo apt install ffmpeg` on Zorin OS / Ubuntu.
- **Zorin OS window list is missing apps (Wayland vs X11):**
  Log out, click your username, click the gear icon at the bottom-right, and pick **Zorin Desktop on Xorg**.
- **Render uses `libx264` instead of NVENC:**
  The app checks whether NVENC works with your FFmpeg + NVIDIA driver and falls back to `libx264`
  automatically if needed.
- **Logs:** `logs/app.log` inside the `ml-depth-pro-2-3d-live-theater` folder.
- **Updating to the latest version:**
  ```bash
  cd ml-depth-pro-2-3d-live-theater
  git pull
  conda activate sbs-depthpro2
  pip install -e .
  pip install -r requirements.txt
  ```
- **Uninstalling:**
  Remove the conda environment and delete the project folder:
  ```bash
  conda deactivate
  conda env remove -n sbs-depthpro2 -y
  ```

---

## Code layout

- `run.py` — desktop entry point (`run.sh` launcher on Linux, `run.bat` launcher on Windows)
- `app.py` — optional browser UI (Gradio)
- `modules/ui.py` — main window, borderless fullscreen view, shortcut panel
- `modules/window_capture.py` — live window capture (X11 XComposite/MIT-SHM on Linux, Win32 `PrintWindow` on Windows) and webcam capture
- `modules/xshm.py` — Linux X11 MIT-SHM fast grab (`F8`) and fast display (`F9`)
- `modules/state.py` — settings (saved to `settings.json`) and runtime state
- `sbs_stereo.py` — GPU stereo rendering and hole filling
- `video_pipeline.py` — Depth Pro 2 inference and FFmpeg encoding (NVENC with `libx264` fallback)
- `fast_depthpro2.py` — FP16 Triton fast path for real-time depth, CUDA graphs (`F7`)
- `src/depth_pro_2/` — Apple's Depth Pro 2 library (upstream)

## Credits and licenses

Depth Pro 2 is by Apple; see `LICENSE` and `LICENSE_MODEL`. The model weights are downloaded from
Apple on first launch and are covered by `LICENSE_MODEL`, which permits non-commercial research use.
