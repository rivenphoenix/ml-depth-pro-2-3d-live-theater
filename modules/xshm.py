"""MIT-SHM (X shared memory) fast paths for live mode, via ctypes on libX11/libXext.

- ``ShmWindowGrabber``: grab a (composite-redirected) window into shared memory
  instead of streaming ~8 MB per frame through python-xlib's socket.
- ``ShmWindowBlitter``: draw an RGB frame straight into an X window (e.g. the Tk
  canvas) instead of Tk's PhotoImage conversion + XPutImage.

Each object owns its own Display connection and must be used from one thread.
An X error handler is chained (not replaced) so Tk's own handler keeps working.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import threading

import numpy as np

LOGGER = logging.getLogger("xshm")

_c_ulong = ctypes.c_ulong
_vp = ctypes.c_void_p


class _XShmSegmentInfo(ctypes.Structure):
    _fields_ = [("shmseg", _c_ulong), ("shmid", ctypes.c_int), ("shmaddr", _vp), ("readOnly", ctypes.c_int)]


class _XImage(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int), ("height", ctypes.c_int), ("xoffset", ctypes.c_int), ("format", ctypes.c_int),
        ("data", _vp), ("byte_order", ctypes.c_int), ("bitmap_unit", ctypes.c_int),
        ("bitmap_bit_order", ctypes.c_int), ("bitmap_pad", ctypes.c_int), ("depth", ctypes.c_int),
        ("bytes_per_line", ctypes.c_int), ("bits_per_pixel", ctypes.c_int),
        ("red_mask", _c_ulong), ("green_mask", _c_ulong), ("blue_mask", _c_ulong),
        ("obdata", _vp), ("f", _vp * 6),
    ]


class _XWindowAttributes(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int), ("y", ctypes.c_int), ("width", ctypes.c_int), ("height", ctypes.c_int),
        ("border_width", ctypes.c_int), ("depth", ctypes.c_int), ("visual", _vp), ("root", _c_ulong),
        ("class_", ctypes.c_int), ("bit_gravity", ctypes.c_int), ("win_gravity", ctypes.c_int),
        ("backing_store", ctypes.c_int), ("backing_planes", _c_ulong), ("backing_pixel", _c_ulong),
        ("save_under", ctypes.c_int), ("colormap", _c_ulong), ("map_installed", ctypes.c_int),
        ("map_state", ctypes.c_int), ("all_event_masks", ctypes.c_long), ("your_event_mask", ctypes.c_long),
        ("do_not_propagate_mask", ctypes.c_long), ("override_redirect", ctypes.c_int), ("screen", _vp),
    ]


class _XErrorEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int), ("display", _vp), ("resourceid", _c_ulong), ("serial", _c_ulong),
        ("error_code", ctypes.c_ubyte), ("request_code", ctypes.c_ubyte), ("minor_code", ctypes.c_ubyte),
    ]


_ZPixmap = 2
_IPC_PRIVATE = 0
_IPC_CREAT = 0o1000
_IPC_RMID = 0
_ALL_PLANES = _c_ulong(0xFFFFFFFF)

_lib_lock = threading.Lock()
_libs: tuple | None = None
_our_displays: dict[int, list[int]] = {}  # display ptr -> [error count]
_prev_handler = None
_handler_ref = None


def _load():
    global _libs, _prev_handler, _handler_ref
    with _lib_lock:
        if _libs is not None:
            return _libs
        x11 = ctypes.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
        xext = ctypes.CDLL(ctypes.util.find_library("Xext") or "libXext.so.6")
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)

        x11.XOpenDisplay.restype = _vp
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XCloseDisplay.argtypes = [_vp]
        x11.XGetWindowAttributes.argtypes = [_vp, _c_ulong, ctypes.POINTER(_XWindowAttributes)]
        x11.XCreateGC.restype = _vp
        x11.XCreateGC.argtypes = [_vp, _c_ulong, _c_ulong, _vp]
        x11.XFreeGC.argtypes = [_vp, _vp]
        x11.XSync.argtypes = [_vp, ctypes.c_int]
        x11.XFree.argtypes = [_vp]
        handler_t = ctypes.CFUNCTYPE(ctypes.c_int, _vp, ctypes.POINTER(_XErrorEvent))
        x11.XSetErrorHandler.restype = _vp
        x11.XSetErrorHandler.argtypes = [handler_t]

        xext.XShmQueryExtension.argtypes = [_vp]
        xext.XShmCreateImage.restype = ctypes.POINTER(_XImage)
        xext.XShmCreateImage.argtypes = [
            _vp, _vp, ctypes.c_uint, ctypes.c_int, _vp, ctypes.POINTER(_XShmSegmentInfo), ctypes.c_uint, ctypes.c_uint,
        ]
        xext.XShmAttach.argtypes = [_vp, ctypes.POINTER(_XShmSegmentInfo)]
        xext.XShmDetach.argtypes = [_vp, ctypes.POINTER(_XShmSegmentInfo)]
        xext.XShmGetImage.argtypes = [_vp, _c_ulong, ctypes.POINTER(_XImage), ctypes.c_int, ctypes.c_int, _c_ulong]
        xext.XShmPutImage.argtypes = [
            _vp, _c_ulong, _vp, ctypes.POINTER(_XImage), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_int,
        ]

        libc.shmget.restype = ctypes.c_int
        libc.shmget.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_int]
        libc.shmat.restype = _vp
        libc.shmat.argtypes = [ctypes.c_int, _vp, ctypes.c_int]
        libc.shmdt.argtypes = [_vp]
        libc.shmctl.argtypes = [ctypes.c_int, ctypes.c_int, _vp]

        # Chain an error handler: count errors on our own displays, pass everything else
        # (e.g. Tk's connection) to the previously installed handler.
        def _on_error(dpy, ev):
            slot = _our_displays.get(int(dpy or 0))
            if slot is not None:
                slot[0] += 1
                e = ev.contents
                slot[1] = (int(e.error_code), int(e.request_code), int(e.minor_code))
                return 0
            if _prev_handler:
                return handler_t(_prev_handler)(dpy, ev)
            return 0

        _handler_ref = handler_t(_on_error)
        _prev_handler = x11.XSetErrorHandler(_handler_ref)
        _libs = (x11, xext, libc)
        return _libs


class _ShmImage:
    """One XShm image + segment bound to a display, sized w x h for a visual/depth."""

    def __init__(self, dpy: int, visual: int, depth: int, w: int, h: int) -> None:
        x11, xext, libc = _load()
        self._dpy = dpy
        self.info = _XShmSegmentInfo()
        self.img = xext.XShmCreateImage(dpy, visual, depth, _ZPixmap, None, ctypes.byref(self.info), w, h)
        if not self.img:
            raise RuntimeError("XShmCreateImage failed")
        im = self.img.contents
        if im.bits_per_pixel != 32:
            x11.XFree(self.img)
            raise RuntimeError(f"unsupported bits_per_pixel={im.bits_per_pixel}")
        size = im.bytes_per_line * h
        shmid = libc.shmget(_IPC_PRIVATE, size, _IPC_CREAT | 0o600)
        if shmid < 0:
            x11.XFree(self.img)
            raise OSError(ctypes.get_errno(), "shmget failed")
        addr = libc.shmat(shmid, None, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            libc.shmctl(shmid, _IPC_RMID, None)
            x11.XFree(self.img)
            raise OSError(ctypes.get_errno(), "shmat failed")
        self.info.shmid = shmid
        self.info.shmaddr = addr
        self.info.readOnly = 0
        im.data = addr
        ok = xext.XShmAttach(dpy, ctypes.byref(self.info))
        x11.XSync(dpy, 0)
        libc.shmctl(shmid, _IPC_RMID, None)  # freed automatically once both sides detach
        if not ok:
            libc.shmdt(addr)
            x11.XFree(self.img)
            raise RuntimeError("XShmAttach failed")
        self.w, self.h, self.stride = w, h, im.bytes_per_line
        buf = (ctypes.c_ubyte * size).from_address(addr)
        self.view = np.frombuffer(buf, dtype=np.uint8).reshape(h, self.stride // 4, 4)[:, :w, :]

    def free(self) -> None:
        if self.img is None:
            return
        x11, xext, libc = _load()
        try:
            xext.XShmDetach(self._dpy, ctypes.byref(self.info))
            x11.XSync(self._dpy, 0)
            self.img.contents.data = None
            x11.XFree(self.img)
            libc.shmdt(self.info.shmaddr)
        except Exception:
            pass
        self.img = None
        self.view = None


class _ShmBase:
    def __init__(self) -> None:
        x11, xext, _ = _load()
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            raise RuntimeError("XOpenDisplay failed")
        if not xext.XShmQueryExtension(dpy):
            x11.XCloseDisplay(dpy)
            raise RuntimeError("MIT-SHM not available")
        self._dpy = dpy
        self._err = [0, None]  # [error count, last (error_code, request_code, minor_code)]
        _our_displays[int(dpy)] = self._err
        self._img: _ShmImage | None = None
        self._key: tuple | None = None

    def _attrs(self, wid: int) -> _XWindowAttributes | None:
        x11, _, _ = _load()
        a = _XWindowAttributes()
        before = self._err[0]
        ok = x11.XGetWindowAttributes(self._dpy, wid, ctypes.byref(a))
        if not ok or self._err[0] != before:
            return None
        return a

    def _ensure_image(self, a: _XWindowAttributes, w: int, h: int) -> _ShmImage:
        key = (int(a.visual or 0), a.depth, w, h)
        if self._img is None or self._key != key:
            if self._img is not None:
                self._img.free()
            self._img = None
            self._img = _ShmImage(self._dpy, a.visual, a.depth, w, h)
            self._key = key
        return self._img

    def close(self) -> None:
        x11, _, _ = _load()
        if self._img is not None:
            self._img.free()
            self._img = None
        if self._dpy:
            try:
                x11.XCloseDisplay(self._dpy)
            except Exception:
                pass
            _our_displays.pop(int(self._dpy), None)
            self._dpy = None


class ShmWindowGrabber(_ShmBase):
    """Grab a window's pixels as a fresh ``(H, W, 4)`` BGRA array via MIT-SHM.

    The window must already be composite-redirected (the app's python-xlib capturer
    does that), so covered/off-screen contents are still valid.
    """

    def grab_view(self, wid: int) -> np.ndarray | None:
        """Grab into the shared buffer and return a BGRA view of it.

        Zero-copy: the view is overwritten by the next grab, so convert/copy it first.
        """
        x11, xext, _ = _load()
        a = self._attrs(wid)
        if a is None or a.width < 16 or a.height < 16:
            return None
        img = self._ensure_image(a, a.width, a.height)
        before = self._err[0]
        ok = xext.XShmGetImage(self._dpy, wid, img.img, 0, 0, _ALL_PLANES)
        if not ok or self._err[0] != before:
            return None
        return img.view

    def grab_bgra(self, wid: int) -> np.ndarray | None:
        view = self.grab_view(wid)
        return None if view is None else np.array(view, copy=True)


class ShmWindowBlitter(_ShmBase):
    """Draw RGB uint8 frames straight into an X window (24/32-bit TrueColor, BGRX)."""

    def __init__(self, wid: int) -> None:
        super().__init__()
        self._wid = int(wid)
        # The GC is created on the first draw where the window is confirmed to exist: a window
        # Tk has only just created may not have reached the X server yet, and a GC made against
        # it then is invalid for good (every draw fails with BadGC).
        self._gc = None

    def _ensure_gc(self) -> bool:
        if self._gc is not None:
            return True
        x11, _, _ = _load()
        before = self._err[0]
        gc = x11.XCreateGC(self._dpy, self._wid, 0, None)
        x11.XSync(self._dpy, 0)
        if not gc or self._err[0] != before:
            if gc:
                x11.XFreeGC(self._dpy, gc)
            return False
        self._gc = gc
        return True

    def blit_rgb(self, rgb: np.ndarray, dst_x: int = 0, dst_y: int = 0) -> bool:
        return self._blit(rgb, dst_x, dst_y, bgr=False)

    def blit_bgr(self, bgr: np.ndarray, dst_x: int = 0, dst_y: int = 0) -> bool:
        return self._blit(bgr, dst_x, dst_y, bgr=True)

    def _blit(self, src: np.ndarray, dst_x: int, dst_y: int, bgr: bool) -> bool:
        import cv2

        x11, xext, _ = _load()
        h, w = src.shape[:2]
        a = self._attrs(self._wid)
        if a is None or a.depth not in (24, 32) or not self._ensure_gc():
            return False
        img = self._ensure_image(a, w, h)
        out = cv2.cvtColor(src, cv2.COLOR_BGR2BGRA if bgr else cv2.COLOR_RGB2BGRA, dst=img.view)
        if out is not img.view:  # padded stride -> cv2 allocated its own buffer
            img.view[...] = out
        before = self._err[0]
        xext.XShmPutImage(self._dpy, self._wid, self._gc, img.img, 0, 0, dst_x, dst_y, w, h, 0)
        x11.XSync(self._dpy, 0)  # server has read the buffer before we overwrite it next frame
        return self._err[0] == before

    def close(self) -> None:
        if getattr(self, "_gc", None) and self._dpy:
            x11, _, _ = _load()
            try:
                x11.XFreeGC(self._dpy, self._gc)
            except Exception:
                pass
            self._gc = None
        super().close()
