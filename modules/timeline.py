"""Native Tkinter video timeline widget with playhead scrubbing and trim handles.

Inspired by iRoopDeepFaceCam's VideoTimeline:
  - White playhead indicator for scrubbing to any frame
  - Draggable green Start handle and orange End handle defining the render clip range
  - Clear MM:SS.ss timecodes and selected duration readout
"""

from __future__ import annotations

import tkinter as tk
from typing import Callable

LEFT_PAD = 16
RIGHT_PAD = 235
TRACK_Y = 20
HANDLE_H = 10

# Negative sizes are pixels (positive point sizes get blown up by Tk HiDPI scaling)
TEXT_FONT = ("DejaVu Sans", -12)
MONO_FONT = ("DejaVu Sans Mono", -11)


class VideoTimeline(tk.Canvas):
    """Interactive scrub bar with start/end clip range handles."""

    def __init__(
        self,
        master,
        on_seek: Callable[[int], None] | None = None,
        on_range_change: Callable[[int, int], None] | None = None,
        on_scrub_release: Callable[[int], None] | None = None,
    ):
        super().__init__(
            master,
            height=60,
            background="#1a1e24",
            highlightthickness=1,
            highlightbackground="#2f3642",
            cursor="hand2",
        )
        self.on_seek = on_seek
        self.on_range_change = on_range_change
        self.on_scrub_release = on_scrub_release

        self.maximum: int = 1
        self.fps: float = 30.0
        self.position: int = 0
        self.start: int = 0
        self.end: int = 1
        self._dragging: str | None = None  # "start" | "end" | "position"

        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Button-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)

    def reset(self, total_frames: int, fps: float) -> None:
        self.maximum = max(1, int(total_frames) - 1)
        self.fps = max(1e-3, float(fps))
        self.start = 0
        self.end = self.maximum
        self.position = min(self.maximum, int(round(min(2.0, self.maximum / self.fps * 0.1) * self.fps)))
        self._dragging = None
        self._draw()

    def reset_range(self) -> None:
        self.start = 0
        self.end = self.maximum
        self._draw()
        if self.on_range_change:
            self.on_range_change(self.start, self.end)

    def set_position(self, frame: int) -> None:
        self.position = min(self.maximum, max(0, int(frame)))
        self._draw()

    def set_range(self, start: int, end: int) -> None:
        self.start = min(max(0, self.maximum - 1), max(0, int(start)))
        self.end = max(self.start + 1, min(self.maximum, int(end)))
        self._draw()

    def _left(self) -> float:
        return float(LEFT_PAD)

    def _right(self) -> float:
        return float(max(LEFT_PAD + 40, self.winfo_width() - RIGHT_PAD))

    def _x(self, frame: int) -> float:
        l, r = self._left(), self._right()
        return l + (frame / max(1, self.maximum)) * (r - l)

    def _frame(self, x: float) -> int:
        l, r = self._left(), self._right()
        ratio = (x - l) / max(1.0, r - l)
        return min(self.maximum, max(0, int(round(ratio * self.maximum))))

    def _fmt(self, frame: int) -> str:
        sec = frame / max(self.fps, 1e-6)
        mins = int(sec // 60)
        rem = sec % 60.0
        return f"{mins}:{rem:05.2f}"

    def _draw(self) -> None:
        self.delete("all")
        l, r = self._left(), self._right()
        sx, ex = self._x(self.start), self._x(self.end)
        px = self._x(self.position)

        # Full track background
        self.create_line(l, TRACK_Y, r, TRACK_Y, fill="#38414e", width=6, capstyle=tk.ROUND)

        # Selected render range bar
        self.create_line(sx, TRACK_Y, ex, TRACK_Y, fill="#2563eb", width=8, capstyle=tk.ROUND)

        # Start handle (green) and End handle (orange)
        self.create_rectangle(sx - 4, TRACK_Y - HANDLE_H, sx + 4, TRACK_Y + HANDLE_H, fill="#34d399", outline="#064e3b")
        self.create_rectangle(ex - 4, TRACK_Y - HANDLE_H, ex + 4, TRACK_Y + HANDLE_H, fill="#fbbf24", outline="#78350f")

        # Playhead vertical needle + triangle
        self.create_line(px, 5, px, TRACK_Y + HANDLE_H + 2, fill="#f8fafc", width=2)
        self.create_polygon(
            px - 5, TRACK_Y + HANDLE_H + 10,
            px + 5, TRACK_Y + HANDLE_H + 10,
            px, TRACK_Y + HANDLE_H + 2,
            fill="#f8fafc",
            outline="",
        )

        # Right-side range summary
        clip_frames = max(1, self.end - self.start + 1)
        range_str = f"Range: {self._fmt(self.start)} - {self._fmt(self.end)}"
        dur_str = f"Clip:  {self._fmt(clip_frames)} ({clip_frames}f)"
        self.create_text(r + 14, 19, anchor="w", fill="#cbd5e1", text=range_str, font=MONO_FONT)
        self.create_text(r + 14, 39, anchor="w", fill="#94a3b8", text=dur_str, font=MONO_FONT)

        # Current playhead readout centered below track
        pos_str = f"Frame {self.position} / {self.maximum}   ({self._fmt(self.position)})"
        self.create_text((l + r) / 2.0, 49, fill="#e2e8f0", text=pos_str, font=TEXT_FONT)

    def _press(self, event) -> None:
        sx, ex = self._x(self.start), self._x(self.end)
        d_start = abs(event.x - sx)
        d_end = abs(event.x - ex)
        if min(d_start, d_end) <= 10 and abs(event.y - TRACK_Y) <= HANDLE_H + 6:
            self._dragging = "start" if d_start <= d_end else "end"
        else:
            self._dragging = "position"
        self._drag(event)

    def _drag(self, event) -> None:
        if self._dragging is None:
            return
        frame = self._frame(event.x)
        if self._dragging == "start":
            self.start = min(frame, max(0, self.end - 1))
            self.position = self.start
            if self.on_range_change:
                self.on_range_change(self.start, self.end)
        elif self._dragging == "end":
            self.end = max(frame, min(self.maximum, self.start + 1))
            self.position = self.end
            if self.on_range_change:
                self.on_range_change(self.start, self.end)
        else:
            self.position = frame
            if self.on_seek:
                self.on_seek(self.position)
        self._draw()

    def _release(self, event) -> None:
        if self._dragging is None:
            return
        self._drag(event)
        self._dragging = None
        if self.on_scrub_release:
            self.on_scrub_release(self.position)
