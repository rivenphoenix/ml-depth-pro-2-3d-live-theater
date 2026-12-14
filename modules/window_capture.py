"""Live X11 window & webcam capture module for real-time 3D SBS streaming.

Uses X11 ``_NET_CLIENT_LIST`` + ``XComposite`` (via ``python-xlib``) so target windows
(such as Firefox YouTube, Picture-in-Picture, VLC, games, or any desktop window) continue
rendering cleanly into their offscreen backing pixmap even when our borderless fullscreen
3D SBS window completely covers them — no hall-of-mirrors feedback loop!
"""

from __future__ import annotations

import ctypes
import logging
import os
import select
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import ImageGrab

IS_WINDOWS = sys.platform == "win32"

if not IS_WINDOWS:
    try:
        from Xlib import X, XK, display as xdisplay, error as xerror, protocol as xprotocol
        from Xlib.ext import composite as xcomposite
        from Xlib.ext import randr as xrandr

        HAS_XLIB = True
    except Exception:
        HAS_XLIB = False
else:
    HAS_XLIB = False

LOGGER = logging.getLogger("window_capture")


class _FastGrabFlag:
    """F8 toggle (default ON): grab windows via MIT-SHM instead of python-xlib get_image."""

    enabled: bool = True


FAST_GRAB = _FastGrabFlag()

_IGNORE_TITLES = {
    "mutter guard window",
    "desktop icons 1",
    "gjs",
    "@!0,0;bdhf",
    "program manager",
    "windows input experience",
}


# ==============================================================================
# Windows (Win32) window enumeration, PrintWindow capture & monitor geometry
# ==============================================================================

_WIN32_READY = False


def _win32_setup():
    """Configure 64-bit-safe ctypes signatures for Win32 user32/gdi32 APIs once."""
    global _WIN32_READY
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    if not _WIN32_READY:
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowRect.restype = wintypes.BOOL
        user32.GetWindowDC.argtypes = [wintypes.HWND]
        user32.GetWindowDC.restype = wintypes.HDC
        user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        user32.ReleaseDC.restype = ctypes.c_int
        user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
        user32.PrintWindow.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
        user32.MonitorFromPoint.restype = wintypes.HMONITOR

        gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        gdi32.CreateCompatibleDC.restype = wintypes.HDC
        gdi32.DeleteDC.argtypes = [wintypes.HDC]
        gdi32.DeleteDC.restype = wintypes.BOOL
        gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        gdi32.SelectObject.restype = wintypes.HGDIOBJ
        gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        gdi32.DeleteObject.restype = wintypes.BOOL
        gdi32.CreateDIBSection.argtypes = [
            wintypes.HDC,
            ctypes.c_void_p,
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            wintypes.HANDLE,
            wintypes.DWORD,
        ]
        gdi32.CreateDIBSection.restype = wintypes.HBITMAP
        gdi32.BitBlt.argtypes = [
            wintypes.HDC,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HDC,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.DWORD,
        ]
        gdi32.BitBlt.restype = wintypes.BOOL
        _WIN32_READY = True
    return user32, gdi32


class _Win32BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


class _Win32BitmapInfo(ctypes.Structure):
    _fields_ = [("bmiHeader", _Win32BitmapInfoHeader), ("bmiColors", ctypes.c_uint32 * 3)]


def _win32_list_open_windows(exclude_substrings: tuple[str, ...]) -> list[CaptureSource]:
    from ctypes import wintypes

    results: list[CaptureSource] = []
    seen: set[int] = set()
    try:
        user32, _ = _win32_setup()
        enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd, _lparam):
            wid = int(hwnd)
            if wid in seen or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            seen.add(wid)
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            name = buf.value.strip()
            low = name.lower()
            if not name or low in _IGNORE_TITLES or any(ex in low for ex in exclude_substrings):
                return True
            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            w = int(rect.right - rect.left)
            h = int(rect.bottom - rect.top)
            if w < 64 or h < 64:
                return True
            results.append(CaptureSource(kind="window", ident=str(wid), title=name, width=w, height=h))
            return True

        user32.EnumWindows(enum_proc_t(_cb), 0)
    except Exception as exc:
        LOGGER.debug("Win32 EnumWindows failed: %s", exc)
    return results


def _win32_grab_window_bgra(hwnd_int: int) -> tuple[np.ndarray | None, bool]:
    """Capture a Win32 HWND as ``(H, W, 4)`` BGRA uint8. Returns ``(frame, window_exists)``."""
    from ctypes import wintypes

    user32, gdi32 = _win32_setup()
    hwnd = wintypes.HWND(hwnd_int)
    if not user32.IsWindow(hwnd):
        return None, False
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None, True
    w = int(rect.right - rect.left)
    h = int(rect.bottom - rect.top)
    if w < 16 or h < 16:
        return None, True

    win_dc = user32.GetWindowDC(hwnd)
    if not win_dc:
        return None, True
    mem_dc = None
    hbmp = None
    old_obj = None
    try:
        mem_dc = gdi32.CreateCompatibleDC(win_dc)
        if not mem_dc:
            return None, True
        bmi = _Win32BitmapInfo()
        bmi.bmiHeader.biSize = ctypes.sizeof(_Win32BitmapInfoHeader)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB
        bits = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(mem_dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not hbmp or not bits.value:
            return None, True
        old_obj = gdi32.SelectObject(mem_dc, hbmp)
        # PW_RENDERFULLCONTENT (2) captures DirectComposition / hardware-accelerated windows (browsers, players)
        ok = bool(user32.PrintWindow(hwnd, mem_dc, 2))
        if not ok:
            ok = bool(user32.PrintWindow(hwnd, mem_dc, 0))
        if not ok:
            ok = bool(gdi32.BitBlt(mem_dc, 0, 0, w, h, win_dc, 0, 0, 0x00CC0020))  # SRCCOPY
        if not ok:
            return None, True
        buf = (ctypes.c_ubyte * (w * h * 4)).from_address(bits.value)
        arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4)).copy()
        return arr, True
    finally:
        if old_obj and mem_dc:
            gdi32.SelectObject(mem_dc, old_obj)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, win_dc)


def _win32_get_monitor_geometry_for_point(px: int, py: int) -> tuple[int, int, int, int] | None:
    from ctypes import wintypes

    class _MonitorInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    try:
        user32, _ = _win32_setup()
        hmon = user32.MonitorFromPoint(wintypes.POINT(int(px), int(py)), 2)  # MONITOR_DEFAULTTONEAREST
        if not hmon:
            return None
        mi = _MonitorInfo()
        mi.cbSize = ctypes.sizeof(_MonitorInfo)
        user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MonitorInfo)]
        user32.GetMonitorInfoW.restype = wintypes.BOOL
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return None
        r = mi.rcMonitor
        w, h = int(r.right - r.left), int(r.bottom - r.top)
        if w > 0 and h > 0:
            return (int(r.left), int(r.top), w, h)
    except Exception:
        return None
    return None


@dataclass
class CaptureSource:
    """Represents a selectable live capture target (X11 window or V4L2 camera)."""

    kind: str  # "window" | "camera"
    ident: str  # X11 window ID (decimal string) or camera index string
    title: str
    width: int = 0
    height: int = 0

    @property
    def label(self) -> str:
        short = self.title if len(self.title) <= 28 else (self.title[:25] + "...")
        if self.kind == "window":
            dim = f" ({self.width}×{self.height})" if (self.width > 0 and self.height > 0) else ""
            return f"Win: {short}{dim} [{self.ident}]"
        return f"Cam: {short} [{self.ident}]"


def list_open_windows(exclude_substrings: tuple[str, ...] = ("depth pro 2",)) -> list[CaptureSource]:
    """List visible top-level desktop windows (X11 on Linux, Win32 on Windows)."""
    results: list[CaptureSource] = []
    seen: set[int] = set()

    if IS_WINDOWS:
        results = _win32_list_open_windows(exclude_substrings)
    elif HAS_XLIB:
        d = None
        try:
            d = xdisplay.Display()
            root = d.screen().root
            atom_clients = d.intern_atom("_NET_CLIENT_LIST")
            atom_name = d.intern_atom("_NET_WM_NAME")
            prop = root.get_full_property(atom_clients, X.AnyPropertyType)
            wids = list(prop.value) if prop else []

            for wid in wids:
                wid_int = int(wid)
                if wid_int in seen:
                    continue
                seen.add(wid_int)
                try:
                    win = d.create_resource_object("window", wid_int)
                    name_prop = win.get_full_property(atom_name, 0)
                    if name_prop and name_prop.value:
                        raw_val = name_prop.value
                        name = raw_val.decode("utf-8", errors="ignore") if isinstance(raw_val, bytes) else str(raw_val)
                    else:
                        wm_name = win.get_wm_name()
                        name = wm_name.decode("utf-8", errors="ignore") if isinstance(wm_name, bytes) else str(wm_name or "")
                    name = name.strip()
                    low = name.lower()
                    if not name or low in _IGNORE_TITLES or low.startswith("@!"):
                        continue
                    if any(ex in low for ex in exclude_substrings):
                        continue
                    geom = win.get_geometry()
                    if geom.width < 64 or geom.height < 64:
                        continue
                    results.append(
                        CaptureSource(
                            kind="window",
                            ident=str(wid_int),
                            title=name,
                            width=int(geom.width),
                            height=int(geom.height),
                        )
                    )
                except Exception:
                    continue
        except Exception as exc:
            LOGGER.debug("_NET_CLIENT_LIST query failed: %s", exc)
        finally:
            if d is not None:
                try:
                    d.close()
                except Exception:
                    pass

    # Fallback via xdotool on Linux if Xlib returned nothing
    if not results and not IS_WINDOWS:
        try:
            out = subprocess.check_output(
                ["xdotool", "search", "--onlyvisible", "--name", ".*"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for wid_str in out.strip().split():
                if not wid_str.isdigit() or int(wid_str) in seen:
                    continue
                seen.add(int(wid_str))
                try:
                    name = subprocess.check_output(
                        ["xdotool", "getwindowname", wid_str],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    ).strip()
                    low = name.lower()
                    if not name or low in _IGNORE_TITLES or low.startswith("@!"):
                        continue
                    if any(ex in low for ex in exclude_substrings):
                        continue
                    results.append(CaptureSource(kind="window", ident=wid_str, title=name))
                except Exception:
                    continue
        except Exception:
            pass

    # Prioritize Picture-in-Picture / YouTube / video players at the top of the list
    def _priority(src: CaptureSource) -> tuple[int, str]:
        low = src.title.lower()
        if "picture-in-picture" in low:
            return (0, low)
        if any(k in low for k in ("youtube", "vlc", "mpv", "firefox", "chrome", "chromium", "netflix", "plex")):
            return (1, low)
        return (2, low)

    results.sort(key=_priority)
    return results


def list_cameras(max_index: int = 4) -> list[CaptureSource]:
    """List available webcams / capture devices (V4L2 on Linux, DirectShow on Windows)."""
    cams: list[CaptureSource] = []
    if IS_WINDOWS:
        for idx in range(max_index):
            cap = None
            try:
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if cap is not None and cap.isOpened():
                    cams.append(CaptureSource(kind="camera", ident=str(idx), title=f"Camera {idx}"))
            except Exception:
                pass
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
        return cams
    for idx in range(max_index):
        dev = Path(f"/dev/video{idx}")
        if not dev.exists():
            continue
        name_file = Path(f"/sys/class/video4linux/video{idx}/name")
        title = name_file.read_text(errors="ignore").strip() if name_file.exists() else f"Video Device {idx}"
        cams.append(CaptureSource(kind="camera", ident=str(idx), title=title))
    return cams


def list_all_live_sources() -> list[CaptureSource]:
    """Return all open desktop windows followed by available cameras."""
    return list_open_windows() + list_cameras()


def apply_crop_pct(
    frame: np.ndarray,
    top_pct: float = 0.0,
    bottom_pct: float = 0.0,
    left_pct: float = 0.0,
    right_pct: float = 0.0,
) -> np.ndarray:
    """Crop percentage margins off a captured frame (useful for hiding browser tabs/bars)."""
    h, w = frame.shape[:2]
    y0 = int(round(h * max(0.0, min(0.45, top_pct / 100.0))))
    y1 = h - int(round(h * max(0.0, min(0.45, bottom_pct / 100.0))))
    x0 = int(round(w * max(0.0, min(0.45, left_pct / 100.0))))
    x1 = w - int(round(w * max(0.0, min(0.45, right_pct / 100.0))))
    if (y1 - y0) < 32 or (x1 - x0) < 32:
        return frame
    return frame[y0:y1, x0:x1]


class WindowStreamCapturer:
    """Thread-owned X11 XComposite window capturer (safe to use while covered by fullscreen).

    Detects destroyed/closed windows cleanly via ``Xlib.error.CatchError`` (zero stderr spam)
    and sets ``self.window_closed = True`` instead of spinning forever on BadWindow.
    """

    def __init__(self, wid: int) -> None:
        self.wid = int(wid)
        self._display = None
        self._win = None
        self._redirected = False
        self.window_closed: bool = False
        self._consecutive_failures: int = 0
        self._shm = None
        self._shm_failed = False

    def _ensure_open(self) -> bool:
        if not HAS_XLIB:
            return False
        if self._display is None:
            self._display = xdisplay.Display()
            self._win = self._display.create_resource_object("window", self.wid)
            # Check existence cleanly with CatchError so BadWindow never spams stderr
            ec = xerror.CatchError(xerror.BadWindow, xerror.BadDrawable)
            self._win.composite_redirect_window(xcomposite.RedirectAutomatic, onerror=ec)
            self._display.sync()
            if ec.get_error() is not None:
                self.close()
                return False
            self._redirected = True
        return True

    def grab_bgra(self) -> np.ndarray | None:
        """Grab current window pixels as writable ``(H, W, 4)`` BGRA uint8, or ``None`` if unavailable."""
        if self.window_closed:
            return None

        if IS_WINDOWS:
            try:
                frame, exists = _win32_grab_window_bgra(self.wid)
                if not exists:
                    self._consecutive_failures += 1
                    if self._consecutive_failures >= 3:
                        self.window_closed = True
                    return None
                if frame is not None:
                    self._consecutive_failures = 0
                    return frame
                self._consecutive_failures += 1
            except Exception:
                self._consecutive_failures += 1
                if self._consecutive_failures >= 15:
                    self.window_closed = True
            return None

        if HAS_XLIB:
            try:
                if self._ensure_open() and self._win is not None:
                    if FAST_GRAB.enabled:
                        fast = self._shm_grab()
                        if fast is not None:
                            self._consecutive_failures = 0
                            return fast
                    geom = self._win.get_geometry()
                    w, h = int(geom.width), int(geom.height)
                    if w < 16 or h < 16:
                        return None
                    raw = self._win.get_image(0, 0, w, h, X.ZPixmap, 0xFFFFFFFF)
                    arr = np.frombuffer(raw.data, dtype=np.uint8)
                    if arr.size == h * w * 4:
                        self._consecutive_failures = 0
                        return np.array(arr.reshape((h, w, 4)), copy=True)
            except xerror.BadWindow:
                self._consecutive_failures += 1
                self.close()
                if self._consecutive_failures >= 3:
                    self.window_closed = True
                return None
            except Exception:
                self._consecutive_failures += 1
                self.close()
                if self._consecutive_failures >= 15:
                    self.window_closed = True
                    return None

        # Fallback: xdotool bbox + ImageGrab (only if window still exists)
        try:
            geom_txt = subprocess.check_output(
                ["xdotool", "getwindowgeometry", "--shell", str(self.wid)],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            )
            info = dict(line.split("=", 1) for line in geom_txt.splitlines() if "=" in line)
            x, y, w, h = int(info["X"]), int(info["Y"]), int(info["WIDTH"]), int(info["HEIGHT"])
            if w > 16 and h > 16:
                img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
                rgb = np.array(img, dtype=np.uint8)
                self._consecutive_failures = 0
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGRA)
        except Exception:
            self._consecutive_failures += 1
            if self._consecutive_failures >= 5:
                self.window_closed = True
        return None

    def _shm_grab(self) -> np.ndarray | None:
        """MIT-SHM grab (F8 toggle). Returns None to fall back to the python-xlib path."""
        if self._shm_failed:
            return None
        try:
            if self._shm is None:
                from modules.xshm import ShmWindowGrabber

                self._shm = ShmWindowGrabber()
            return self._shm.grab_bgra(self.wid)
        except Exception as exc:
            LOGGER.warning("Fast SHM grab unavailable, using python-xlib: %s", exc)
            self._shm_failed = True
            return None

    def close(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None
        if self._display is not None:
            try:
                self._display.close()
            except Exception:
                pass
        self._display = None
        self._win = None
        self._redirected = False


class CameraStreamCapturer:
    """OpenCV V4L2 camera / HDMI capture-card reader returning BGRA frames."""

    def __init__(self, camera_index: int) -> None:
        self.camera_index = int(camera_index)
        self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW) if IS_WINDOWS else cv2.VideoCapture(self.camera_index)

    def grab_bgra(self) -> np.ndarray | None:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = None


class ThreadedCaptureStream:
    """Dedicated 1-slot background grabber overlapping X11/V4L2 capture with GPU inference.

    Owns the underlying ``WindowStreamCapturer`` or ``CameraStreamCapturer`` strictly on its
    own thread (required for python-xlib thread safety) and always exposes the freshest frame
    with zero waiting on the GPU thread and zero depth lag (each frame is still depth-inferred
    and stereo-warped with its own exact pixels).
    """

    # X11 window grabs run through pure-Python Xlib and hold the GIL. Free-running, they ran
    # 190-600x/s (almost every frame discarded) and starved the GPU thread's kernel launches
    # (measured: 25.6 -> 40.1 FPS at the 384px tier once paced). Window sources are therefore
    # paced to the consumer: one grab per consumed frame, timed to finish just before the GPU
    # loop asks for it, so frames stay fresh. Camera sources keep free-running reads (OpenCV
    # releases the GIL, and V4L2 buffers would go stale if not drained).
    # Set SBS_CAPTURE_PACING=0 to restore the original free-running grabber for windows.
    _PACING_ENABLED = os.environ.get("SBS_CAPTURE_PACING", "1") != "0"
    _PACE_MAX_AGE_S = 0.040  # refresh an unconsumed frame once it is this old (consumer stalls)
    _PACE_STALL_S = 0.5  # consumer gaps longer than this (model load, pause) are ignored for timing

    def __init__(self, factory: Callable[[], WindowStreamCapturer | CameraStreamCapturer]) -> None:
        self._factory = factory
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._latest_bgra: np.ndarray | None = None
        self._seq: int = 0
        self.window_closed: bool = False
        # Pacing state (window sources only)
        self._latest_t: float = 0.0  # perf_counter() when the latest frame was published
        self._taken_seq: int = 0  # newest seq handed to the consumer
        self._last_take_t: float | None = None  # when the consumer last received a frame
        self._proc_ema: float | None = None  # consumer's own per-frame work time (excludes waiting)
        self._grab_ema: float | None = None  # duration of one grab_bgra()
        self._consumer_waiting: bool = False
        self._thread = threading.Thread(target=self._run, name="sbs_frame_grabber", daemon=True)
        self._thread.start()

    def _wait_for_grab_slot(self) -> bool:
        """Sleep until the next paced window grab should start. Returns ``False`` when stopping."""
        with self._cond:
            while not self._stop.is_set():
                now = time.perf_counter()
                if self._consumer_waiting:
                    due = now  # consumer is already asking for a newer frame -> grab now
                elif self._latest_bgra is not None and self._seq != self._taken_seq:
                    # A frame is waiting to be consumed: only refresh it once it gets stale.
                    due = self._latest_t + self._PACE_MAX_AGE_S
                elif (
                    self._last_take_t is not None
                    and self._proc_ema is not None
                    and self._grab_ema is not None
                ):
                    # Finish the grab a few ms before the consumer is expected to ask again.
                    margin = 0.004 + min(0.008, 0.1 * self._proc_ema)
                    due = self._last_take_t + self._proc_ema - self._grab_ema - margin
                else:
                    due = now  # no timing stats yet -> grab immediately
                delay = due - now
                if delay <= 0.0:
                    return True
                # Woken early when the consumer takes a frame or close() is called.
                self._cond.wait(timeout=min(delay, 0.05))
        return False

    def _run(self) -> None:
        capturer = self._factory()
        pace = self._PACING_ENABLED and isinstance(capturer, WindowStreamCapturer)
        try:
            while not self._stop.is_set():
                if pace and not self._wait_for_grab_slot():
                    break
                t0 = time.perf_counter()
                bgra = capturer.grab_bgra()
                if getattr(capturer, "window_closed", False):
                    with self._cond:
                        self.window_closed = True
                        self._cond.notify_all()
                    break
                if bgra is None:
                    if self._stop.wait(0.015):
                        break
                    continue
                t1 = time.perf_counter()
                with self._cond:
                    if pace:
                        dur = t1 - t0
                        self._grab_ema = dur if self._grab_ema is None else 0.7 * self._grab_ema + 0.3 * dur
                    self._latest_bgra = bgra
                    self._latest_t = t1
                    self._seq += 1
                    self._cond.notify_all()
        finally:
            try:
                capturer.close()
            except Exception:
                pass

    def get_latest(self, last_seq: int = 0, timeout: float = 0.08) -> tuple[int, np.ndarray | None]:
        """Return ``(seq, bgra)`` immediately if a fresher frame is ready, else wait briefly."""
        with self._cond:
            t_req = time.perf_counter()
            if self._last_take_t is not None:
                proc = t_req - self._last_take_t
                if proc < self._PACE_STALL_S:
                    self._proc_ema = proc if self._proc_ema is None else 0.7 * self._proc_ema + 0.3 * proc
            if self._seq == last_seq and not self.window_closed and not self._stop.is_set():
                self._consumer_waiting = True
                self._cond.notify_all()  # wake a paced grabber that is sleeping until its slot
                self._cond.wait(timeout=timeout)
                self._consumer_waiting = False
            if self._latest_bgra is not None:
                self._last_take_t = time.perf_counter()
                if self._seq != self._taken_seq:
                    self._taken_seq = self._seq
                    self._cond.notify_all()  # let the paced grabber schedule the next grab
            return self._seq, self._latest_bgra

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.5)


# ==============================================================================
# X11 Target-Window Focus Passthrough & Global Hotkeys (Live Fullscreen Overlay)
# ==============================================================================


def get_monitor_geometry_for_point(px: int, py: int) -> tuple[int, int, int, int] | None:
    """Return live ``(x, y, width, height)`` of the monitor containing ``(px, py)``.

    Uses X11 RandR on Linux (cached ~0.2 ms, zero DDC/EDID probe) and Win32 MonitorFromPoint on Windows.
    """
    if IS_WINDOWS:
        return _win32_get_monitor_geometry_for_point(px, py)
    if not HAS_XLIB:
        return None
    d = None
    try:
        d = xdisplay.Display()
        scr = d.screen()
        root = scr.root
        monitors: list[tuple[int, int, int, int]] = []
        try:
            res = xrandr.get_screen_resources_current(root)
            for crtc in res.crtcs:
                info = xrandr.get_crtc_info(root, crtc, res.config_timestamp)
                if info.width > 0 and info.height > 0:
                    monitors.append((int(info.x), int(info.y), int(info.width), int(info.height)))
        except Exception:
            pass
        for mx, my, mw, mh in monitors:
            if mx <= px < mx + mw and my <= py < my + mh:
                return (mx, my, mw, mh)
        if monitors:
            return monitors[0]
        return (0, 0, int(scr.width_in_pixels), int(scr.height_in_pixels))
    except Exception:
        return None
    finally:
        if d is not None:
            try:
                d.close()
            except Exception:
                pass


def _top_x11_window(d, wid: int):
    """Return the direct child of X11 root owning ``wid`` (handles Tk wrapper windows cleanly)."""
    root_id = d.screen().root.id
    cur = d.create_resource_object("window", int(wid))
    for _ in range(8):
        tree = cur.query_tree()
        if tree.parent.id == root_id or tree.parent.id == 0:
            return cur
        cur = tree.parent
    return cur


def focus_window_under_overlay(target_wid: int, overlay_wid: int | None = None) -> bool:
    """Give native X11 keyboard focus to ``target_wid`` while keeping ``overlay_wid`` visually on top.

    Sends EWMH ``_NET_ACTIVE_WINDOW`` (unminimizes & activates Firefox/Chromium/GTK/SDL/games),
    direct ``XSetInputFocus`` (bypasses Mutter focus-stealing prevention), and ICCCM
    ``WM_TAKE_FOCUS`` when supported, then immediately raises the ``override_redirect`` overlay
    above the stack without touching input focus.
    """
    if not HAS_XLIB or not target_wid:
        return False
    d = None
    try:
        d = xdisplay.Display()
        root = d.screen().root
        t_win = d.create_resource_object("window", int(target_wid))
        ec = xerror.CatchError(xerror.BadWindow, xerror.BadMatch)

        # 1. EWMH _NET_ACTIVE_WINDOW (source=2 pager -> wakes browsers, video players, games)
        atom_act = d.intern_atom("_NET_ACTIVE_WINDOW")
        ev = xprotocol.event.ClientMessage(
            window=t_win,
            client_type=atom_act,
            data=(32, [2, X.CurrentTime, 0, 0, 0]),
        )
        root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)

        # 2. Direct XSetInputFocus on client window (ensures immediate focus under Mutter)
        t_win.set_input_focus(X.RevertToParent, X.CurrentTime, onerror=ec)

        # 3. ICCCM WM_TAKE_FOCUS for locally-active toolkits (Firefox/GTK/Chrome/Java)
        atom_proto = d.intern_atom("WM_PROTOCOLS")
        atom_take = d.intern_atom("WM_TAKE_FOCUS")
        prop = t_win.get_full_property(atom_proto, X.AnyPropertyType)
        if prop and atom_take in list(prop.value):
            ev_tf = xprotocol.event.ClientMessage(
                window=t_win,
                client_type=atom_proto,
                data=(32, [atom_take, X.CurrentTime, 0, 0, 0]),
            )
            t_win.send_event(ev_tf, event_mask=0)

        # 4. Keep override_redirect SBS overlay's top-level wrapper visually above everything
        if overlay_wid:
            o_top = _top_x11_window(d, int(overlay_wid))
            o_top.configure(stack_mode=X.Above, onerror=ec)

        d.sync()
        return ec.get_error() is None
    except Exception as exc:
        LOGGER.debug("focus_window_under_overlay failed: %s", exc)
        return False
    finally:
        if d is not None:
            try:
                d.close()
            except Exception:
                pass


def raise_window_no_focus(wid: int) -> None:
    """Raise an X11 window (its top-level wrapper) to the top without changing keyboard focus."""
    if not HAS_XLIB or not wid:
        return
    d = None
    try:
        d = xdisplay.Display()
        ec = xerror.CatchError(xerror.BadWindow, xerror.BadMatch)
        top = _top_x11_window(d, int(wid))
        top.configure(stack_mode=X.Above, onerror=ec)
        d.sync()
    except Exception:
        pass
    finally:
        if d is not None:
            try:
                d.close()
            except Exception:
                pass


def focus_overlay_window(overlay_wid: int) -> bool:
    """Explicitly give keyboard focus to an ``override_redirect`` Tk overlay window."""
    if IS_WINDOWS and overlay_wid:
        try:
            from ctypes import wintypes

            user32, _ = _win32_setup()
            return bool(user32.SetForegroundWindow(wintypes.HWND(int(overlay_wid))))
        except Exception:
            return False
    if not HAS_XLIB or not overlay_wid:
        return False
    d = None
    try:
        d = xdisplay.Display()
        ec = xerror.CatchError(xerror.BadWindow, xerror.BadMatch)
        o_top = _top_x11_window(d, int(overlay_wid))
        o_top.configure(stack_mode=X.Above, onerror=ec)
        o_top.set_input_focus(X.RevertToParent, X.CurrentTime, onerror=ec)
        d.sync()
        return ec.get_error() is None
    except Exception:
        return False
    finally:
        if d is not None:
            try:
                d.close()
            except Exception:
                pass


class GlobalHotkeyListener:
    """Event-driven X11 ``XGrabKey`` + RandR screen-change watcher (0% idle CPU, zero polling).

    Runs on a dedicated thread with its own X11 connection and ``select()`` polling,
    and guarantees all grabbed keys are cleanly released on ``stop()``.
    """

    def __init__(
        self,
        on_f11: Callable[[], None] | None = None,
        on_f10: Callable[[], None] | None = None,
        on_screen_change: Callable[[], None] | None = None,
        on_f8: Callable[[], None] | None = None,
        on_f9: Callable[[], None] | None = None,
        on_f7: Callable[[], None] | None = None,
    ) -> None:
        self._on_f11 = on_f11
        self._on_f10 = on_f10
        self._on_f8 = on_f8
        self._on_f9 = on_f9
        self._on_f7 = on_f7
        self._on_screen_change = on_screen_change
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if HAS_XLIB and (on_f11 is not None or on_f10 is not None or on_screen_change is not None):
            self._thread = threading.Thread(target=self._run, name="sbs_global_hotkeys", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        d = None
        grabbed: list[tuple[int, int]] = []
        try:
            d = xdisplay.Display()
            root = d.screen().root
            kc_f11 = d.keysym_to_keycode(XK.XK_F11) if self._on_f11 else 0
            kc_f10 = d.keysym_to_keycode(XK.XK_F10) if self._on_f10 else 0
            kc_f8 = d.keysym_to_keycode(XK.XK_F8) if self._on_f8 else 0
            kc_f9 = d.keysym_to_keycode(XK.XK_F9) if self._on_f9 else 0
            kc_f7 = d.keysym_to_keycode(XK.XK_F7) if self._on_f7 else 0
            mod_variants = (0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask)

            for kc in (kc_f11, kc_f10, kc_f8, kc_f9, kc_f7):
                if not kc:
                    continue
                for mod in mod_variants:
                    ec = xerror.CatchError(xerror.BadAccess)
                    root.grab_key(kc, mod, True, X.GrabModeAsync, X.GrabModeAsync, onerror=ec)
                    d.sync()
                    if ec.get_error() is None:
                        grabbed.append((kc, mod))

            rr_event_base = None
            if self._on_screen_change is not None:
                try:
                    ext = d.query_extension("RANDR")
                    if ext and ext.present:
                        rr_event_base = int(ext.first_event)
                        xrandr.select_input(root, xrandr.RRScreenChangeNotifyMask)
                        d.sync()
                except Exception:
                    rr_event_base = None

            fd = d.fileno()
            while not self._stop.is_set():
                if d.pending_events() == 0:
                    ready, _, _ = select.select([fd], [], [], 0.05)
                    if not ready:
                        continue
                while d.pending_events() > 0 and not self._stop.is_set():
                    ev = d.next_event()
                    if ev.type == X.KeyPress:
                        if kc_f11 and ev.detail == kc_f11 and self._on_f11 is not None:
                            try:
                                self._on_f11()
                            except Exception:
                                pass
                        elif kc_f10 and ev.detail == kc_f10 and self._on_f10 is not None:
                            try:
                                self._on_f10()
                            except Exception:
                                pass
                        elif kc_f8 and ev.detail == kc_f8 and self._on_f8 is not None:
                            try:
                                self._on_f8()
                            except Exception:
                                pass
                        elif kc_f9 and ev.detail == kc_f9 and self._on_f9 is not None:
                            try:
                                self._on_f9()
                            except Exception:
                                pass
                        elif kc_f7 and ev.detail == kc_f7 and self._on_f7 is not None:
                            try:
                                self._on_f7()
                            except Exception:
                                pass
                    elif (
                        rr_event_base is not None
                        and ev.type == rr_event_base + xrandr.RRScreenChangeNotify
                        and self._on_screen_change is not None
                    ):
                        try:
                            self._on_screen_change()
                        except Exception:
                            pass
        except Exception as exc:
            LOGGER.debug("GlobalHotkeyListener stopped: %s", exc)
        finally:
            if d is not None:
                try:
                    root = d.screen().root
                    for kc, mod in grabbed:
                        try:
                            root.ungrab_key(kc, mod)
                        except Exception:
                            pass
                    d.sync()
                except Exception:
                    pass
                try:
                    d.close()
                except Exception:
                    pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
