"""Floating right-side interactive live settings overlay toggled by the ``I`` key.

Designed to float cleanly over the right side of the video preview (both borderless fullscreen,
X11 ``override_redirect`` live window passthrough, and the main studio preview canvas) without
resizing the video canvas or opening X11 popup menus that could misbehave over fullscreen overlays.
Every discrete setting uses instant 1-click segmented/pill controls and every numeric setting has
a live slider with a reset-to-default button, synced two-way with the main sidebar and hotkeys.
"""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from modules.state import STATE, AppSettings

CROP_STEPS = (0, 3, 5, 8, 10, 12, 15, 20, 25)

LIVE_DEPTH_VALUES: list[int] = [384, 448, 512, 640, 768, 960]
FORMAT_SHORT: list[tuple[str, str]] = [
    ("Full", "full_sbs"),
    ("Half", "half_sbs"),
    ("X-Eye", "cross_eye_sbs"),
    ("T-B", "top_bottom"),
    ("Anag", "anaglyph"),
]
FILL_SHORT: list[tuple[str, str]] = [
    ("Mirror", "mirror"),
    ("Stretch", "stretch"),
    ("Telea", "telea"),
]
EDGE_SHORT: list[tuple[str, str]] = [
    ("Auto-Crop", "crop"),
    ("Edge Fill", "pad"),
]
WARP_SHORT: list[tuple[str, str]] = [
    ("Symmetric", "symmetric"),
    ("Left Fixed", "left_fixed"),
]
ASPECT_SHORT: list[tuple[str, str]] = [
    ("Fit 1:1", "fit"),
    ("Fill", "fill"),
    ("Half-SBS", "half_sbs"),
]
RENDER_RES_SHORT: list[tuple[str, int]] = [
    ("Native", 0),
    ("1920", 1920),
    ("1280", 1280),
    ("960", 960),
]
ENCODER_SHORT: list[tuple[str, str]] = [
    ("NVENC", "h264_nvenc"),
    ("x264", "libx264"),
]


def _lbl_for(pairs: list[tuple[str, object]], val: object) -> str:
    for lbl, v in pairs:
        if v == val:
            return lbl
    return pairs[0][0]


def _val_for(pairs: list[tuple[str, object]], lbl: str):
    for l, v in pairs:
        if l == lbl:
            return v
    return pairs[0][1]


class FloatingSettingsOverlay(ctk.CTkFrame):
    """Floating right-side interactive settings HUD overlay (toggled with ``I``)."""

    def __init__(
        self,
        master,
        callbacks: dict[str, Callable],
        width: int = 336,
    ) -> None:
        super().__init__(
            master,
            width=width,
            corner_radius=10,
            fg_color="#0b111c",
            border_width=2,
            border_color="#38bdf8",
        )
        self.pack_propagate(False)
        self._cb = callbacks
        self._syncing: bool = False
        self._in_slider_cb: bool = False
        self._visible: bool = False
        self._width = int(width)
        self._last_place_key: tuple[int, int, int] | None = None
        self._defaults = AppSettings()

        # ---- Top Header Bar ----
        hdr = ctk.CTkFrame(self, fg_color="#111a2b", corner_radius=8)
        hdr.pack(fill="x", padx=6, pady=(6, 4))

        hdr_top = ctk.CTkFrame(hdr, fg_color="transparent")
        hdr_top.pack(fill="x", padx=8, pady=(5, 2))
        ctk.CTkLabel(
            hdr_top,
            text="Live Settings Overlay",
            font=("DejaVu Sans", 12, "bold"),
            text_color="#f8fafc",
            anchor="w",
        ).pack(side="left")

        ctk.CTkButton(
            hdr_top,
            text="✕ (I)",
            width=48,
            height=22,
            corner_radius=5,
            font=("DejaVu Sans", 10, "bold"),
            fg_color="#1e293b",
            hover_color="#b91c1c",
            text_color="#e2e8f0",
            command=lambda: self._fire("close"),
        ).pack(side="right")

        self.status_line1 = ctk.CTkLabel(
            hdr,
            text="Ready",
            font=("DejaVu Sans Mono", 10, "bold"),
            text_color="#38bdf8",
            anchor="w",
            justify="left",
            wraplength=width - 30,
        )
        self.status_line1.pack(fill="x", padx=8, pady=(0, 1))

        self.status_line2 = ctk.CTkLabel(
            hdr,
            text="",
            font=("DejaVu Sans Mono", 9),
            text_color="#94a3b8",
            anchor="w",
            justify="left",
            wraplength=width - 30,
        )
        self.status_line2.pack(fill="x", padx=8, pady=(0, 5))

        # ---- Scrollable Body ----
        self.scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            scrollbar_button_color="#334155",
            scrollbar_button_hover_color="#475569",
        )
        self.scroll.pack(fill="both", expand=True, padx=4, pady=(0, 6))

        self._build_sections()
        self._bind_scroll_recursive(self.scroll)
        self.sync_from_settings()

    # ------------------------------------------------------------------
    # Visibility & placement
    # ------------------------------------------------------------------

    @property
    def visible(self) -> bool:
        return self._visible

    def _place_at(self, top_offset_px: int) -> None:
        try:
            scale = max(0.5, float(self._get_widget_scaling()))
        except Exception:
            scale = 1.0
        try:
            raw_w = int(self.master.winfo_width())
            raw_h = int(self.master.winfo_height())
            if raw_w < 100 or raw_h < 100:
                self.after(60, lambda t=top_offset_px: self._place_at(t) if self._visible else None)
            parent_w = max(360, int(raw_w / scale))
            parent_h = max(260, int(raw_h / scale))
            w = min(self._width, max(260, parent_w - 24))
            h = max(180, parent_h - top_offset_px - 14)
            key = (w, h, int(top_offset_px))
            if self._last_place_key != key:
                self._last_place_key = key
                self.configure(width=w, height=h)
                self.place(relx=1.0, x=-12, y=top_offset_px, anchor="ne")
            self.lift()
        except Exception:
            self.configure(width=self._width, height=480)
            self.place(relx=1.0, x=-12, y=top_offset_px, anchor="ne")
            self.lift()

    def show(self, top_offset_px: int = 58, active_preset_idx: int | None = -1) -> None:
        self._visible = True
        self._last_place_key = None
        self.sync_from_settings(active_preset_idx=active_preset_idx)
        self._place_at(top_offset_px)

    def reposition(self, top_offset_px: int = 58) -> None:
        if self._visible:
            self._place_at(top_offset_px)

    def hide(self) -> None:
        self._visible = False
        self._last_place_key = None
        self.place_forget()

    def update_status(
        self,
        line1: str,
        vram_text: str = "",
        live_playing: bool = False,
        can_unload: bool | None = None,
    ) -> None:
        if line1:
            self.status_line1.configure(text=line1)
        if vram_text:
            self.status_line2.configure(text=vram_text)
        if hasattr(self, "play_btn"):
            if live_playing:
                self.play_btn.configure(text="Pause Live (P)", fg_color="#d97706", hover_color="#b45309")
            else:
                self.play_btn.configure(text="Live Play (P)", fg_color="#16a34a", hover_color="#15803d")
        if can_unload is not None and hasattr(self, "unload_btn"):
            self.unload_btn.configure(
                state="normal" if can_unload else "disabled",
                fg_color="#7f1d1d" if can_unload else "#252c36",
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fire(self, name: str, *args) -> None:
        if self._syncing:
            return
        fn = self._cb.get(name)
        if fn is None:
            return
        is_slider = name in ("strength", "ipd", "popout", "gamma", "maxdisp", "window", "overlap", "crf")
        prev = self._in_slider_cb
        if is_slider:
            self._in_slider_cb = True
        try:
            fn(*args)
        finally:
            self._in_slider_cb = prev

    def _bind_scroll_recursive(self, widget) -> None:
        """Enable Linux X11 mousewheel scrolling anywhere over the floating panel."""
        canvas = getattr(self.scroll, "_parent_canvas", None)
        if canvas is None:
            return

        def _up(_e):
            try:
                canvas.yview_scroll(-3, "units")
            except Exception:
                pass

        def _down(_e):
            try:
                canvas.yview_scroll(3, "units")
            except Exception:
                pass

        stack = [widget]
        while stack:
            w = stack.pop()
            try:
                w.bind("<Button-4>", _up, add="+")
                w.bind("<Button-5>", _down, add="+")
                stack.extend(w.winfo_children())
            except Exception:
                pass

    def _card(self, title: str) -> ctk.CTkFrame:
        card = ctk.CTkFrame(self.scroll, fg_color="#111827", border_width=1, border_color="#253042", corner_radius=7)
        card.pack(fill="x", padx=2, pady=(0, 6))
        ctk.CTkLabel(
            card,
            text=title,
            font=("DejaVu Sans", 10, "bold"),
            text_color="#93c5fd",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(5, 3))
        return card

    def _add_seg_row(
        self,
        parent: ctk.CTkFrame,
        label: str,
        values: list[str],
        cb_name: str,
        value_mapper: Callable[[str], object] | None = None,
        stacked: bool = False,
    ) -> ctk.CTkSegmentedButton:
        if stacked:
            box = ctk.CTkFrame(parent, fg_color="transparent")
            box.pack(fill="x", padx=8, pady=(2, 4))
            ctk.CTkLabel(box, text=label, anchor="w", font=("DejaVu Sans", 10), text_color="#cbd5e1").pack(fill="x")
            seg = ctk.CTkSegmentedButton(
                box,
                values=values,
                height=23,
                font=("DejaVu Sans", 10, "bold"),
                command=lambda v: self._fire(cb_name, value_mapper(v) if value_mapper else v),
            )
            seg.pack(fill="x", pady=(2, 0))
            return seg
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(row, text=label, width=82, anchor="w", font=("DejaVu Sans", 10), text_color="#cbd5e1").pack(
            side="left"
        )
        seg = ctk.CTkSegmentedButton(
            row,
            values=values,
            height=22,
            font=("DejaVu Sans", 10),
            command=lambda v: self._fire(cb_name, value_mapper(v) if value_mapper else v),
        )
        seg.pack(side="right", fill="x", expand=True)
        return seg

    def _add_slider(
        self,
        parent: ctk.CTkFrame,
        label: str,
        from_: float,
        to: float,
        default: float,
        fmt: str,
        cb_name: str,
        steps: int,
    ) -> tuple[ctk.CTkFrame, ctk.CTkSlider, ctk.CTkLabel, ctk.CTkButton]:
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.pack(fill="x", padx=8, pady=(2, 3))
        top = ctk.CTkFrame(box, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkLabel(top, text=label, anchor="w", font=("DejaVu Sans", 10), text_color="#e2e8f0").pack(side="left")

        reset_btn = ctk.CTkButton(
            top,
            text="↺",
            width=20,
            height=18,
            corner_radius=4,
            font=("DejaVu Sans", 11, "bold"),
            fg_color="#1f2937",
            hover_color="#3b4759",
            text_color="#64748b",
        )
        reset_btn.pack(side="right", padx=(5, 0))

        val_lbl = ctk.CTkLabel(
            top,
            text=fmt.format(default),
            anchor="e",
            font=("DejaVu Sans Mono", 10, "bold"),
            text_color="#60a5fa",
        )
        val_lbl.pack(side="right")

        def _style_reset(v: float) -> None:
            if abs(float(v) - float(default)) < 1e-4:
                reset_btn.configure(fg_color="#1f2937", text_color="#64748b")
            else:
                reset_btn.configure(fg_color="#1f538d", text_color="#f8fafc")

        def _on_slide(v: float) -> None:
            val_lbl.configure(text=fmt.format(v))
            _style_reset(v)
            self._fire(cb_name, float(v))

        slider = ctk.CTkSlider(box, from_=from_, to=to, number_of_steps=steps, height=14, command=_on_slide)
        slider.set(default)
        slider.pack(fill="x", pady=(1, 0))

        def _reset() -> None:
            slider.set(default)
            _on_slide(default)

        reset_btn.configure(command=_reset)

        def _set_ui(v: float) -> None:
            slider.set(v)
            val_lbl.configure(text=fmt.format(v))
            _style_reset(v)

        slider._set_val_ui = _set_ui  # type: ignore[attr-defined]
        return box, slider, val_lbl, reset_btn

    # ------------------------------------------------------------------
    # Sections
    # ------------------------------------------------------------------

    def _build_sections(self) -> None:
        d = self._defaults

        # ---- 1. View & Live Actions ----
        c_view = self._card("View & Playback")
        self.view_seg = self._add_seg_row(
            c_view, "View (V)", ["SBS", "Anaglyph", "Depth", "Original"], "view", stacked=True
        )
        self.aspect_seg = self._add_seg_row(
            c_view,
            "Aspect (A)",
            [lbl for lbl, _ in ASPECT_SHORT],
            "aspect",
            value_mapper=lambda l: _val_for(ASPECT_SHORT, l),
            stacked=True,
        )
        act_row = ctk.CTkFrame(c_view, fg_color="transparent")
        act_row.pack(fill="x", padx=8, pady=(2, 6))
        self.play_btn = ctk.CTkButton(
            act_row,
            text="Live Play (P)",
            height=25,
            font=("DejaVu Sans", 10, "bold"),
            fg_color="#16a34a",
            hover_color="#15803d",
            command=lambda: self._fire("toggle_play"),
        )
        self.play_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.unload_btn = ctk.CTkButton(
            act_row,
            text="Unload VRAM",
            width=88,
            height=25,
            font=("DejaVu Sans", 10, "bold"),
            fg_color="#7f1d1d",
            hover_color="#991b1b",
            command=lambda: self._fire("unload_model"),
        )
        self.unload_btn.pack(side="right")

        # ---- 2. 3D Stereo & VR Glasses (All Live!) ----
        c_sbs = self._card("3D Stereo & VR Glasses (Live)")

        self.format_seg = self._add_seg_row(
            c_sbs,
            "3D Format",
            [lbl for lbl, _ in FORMAT_SHORT],
            "sbs_format",
            value_mapper=lambda l: _val_for(FORMAT_SHORT, l),
            stacked=True,
        )
        self.depth_mode_seg = self._add_seg_row(
            c_sbs,
            "Scaling",
            ["Adaptive", "Metric IPD"],
            "depth_mode",
            value_mapper=lambda c: "metric" if c == "Metric IPD" else "adaptive",
        )
        self.strength_box, self.strength_slider, _, _ = self._add_slider(
            c_sbs, "3D Strength (↑/↓)", 0.5, 6.0, d.stereo_strength_pct, "{:.1f}%", "strength", steps=55
        )
        self.ipd_box, self.ipd_slider, _, _ = self._add_slider(
            c_sbs, "Virtual IPD (↑/↓)", 15.0, 200.0, d.ipd_mm, "{:.0f} mm", "ipd", steps=185
        )
        _, self.popout_slider, _, _ = self._add_slider(
            c_sbs, "Pop-Out / Conv ([/])", 0.0, 1.0, d.pop_out, "{:.2f}", "popout", steps=20
        )
        _, self.gamma_slider, _, _ = self._add_slider(
            c_sbs, "Depth Gamma (, / .)", 0.5, 2.0, d.depth_gamma, "{:.2f}", "gamma", steps=30
        )
        _, self.maxdisp_slider, _, _ = self._add_slider(
            c_sbs, "Max Disparity (- / =)", 1.5, 8.0, d.max_disparity_pct, "{:.1f}%", "maxdisp", steps=65
        )
        self.fill_seg = self._add_seg_row(
            c_sbs,
            "Hole Fill",
            [lbl for lbl, _ in FILL_SHORT],
            "fill_method",
            value_mapper=lambda l: _val_for(FILL_SHORT, l),
        )
        self.edge_seg = self._add_seg_row(
            c_sbs,
            "Edges",
            [lbl for lbl, _ in EDGE_SHORT],
            "edge_mode",
            value_mapper=lambda l: _val_for(EDGE_SHORT, l),
        )
        self.warp_seg = self._add_seg_row(
            c_sbs,
            "Warp",
            [lbl for lbl, _ in WARP_SHORT],
            "warp_mode",
            value_mapper=lambda l: _val_for(WARP_SHORT, l),
        )
        ctk.CTkFrame(c_sbs, height=4, fg_color="transparent").pack()

        # ---- 3. Depth Pro 2 Live Engine ----
        c_eng = self._card("Depth Pro 2 H Engine")

        self.live_depth_seg = self._add_seg_row(
            c_eng,
            "Live Depth Size (Q W E R T Y)",
            [str(v) for v in LIVE_DEPTH_VALUES],
            "live_depth_dim",
            value_mapper=int,
            stacked=True,
        )
        self.live_win_seg = self._add_seg_row(
            c_eng,
            "Live Window",
            ["1f", "2f", "3f", "4f"],
            "live_window_frames",
            value_mapper=lambda s: int(s.rstrip("f")),
        )
        self.prec_seg = self._add_seg_row(
            c_eng,
            "Precision",
            ["auto", "fp16", "bf16", "fp32"],
            "precision",
        )
        ctk.CTkFrame(c_eng, height=4, fg_color="transparent").pack()

        # ---- 4. Live Input Crop Margins ----
        c_crop = self._card("Live Input Crop Margins (%)")
        self._crop_lbls: dict[str, ctk.CTkLabel] = {}
        crop_grid = ctk.CTkFrame(c_crop, fg_color="transparent")
        crop_grid.pack(fill="x", padx=8, pady=(2, 4))
        crop_grid.grid_columnconfigure(0, weight=1)
        crop_grid.grid_columnconfigure(1, weight=1)
        for idx, (title, attr) in enumerate(
            (("Top", "crop_top_pct"), ("Bot", "crop_bottom_pct"), ("Left", "crop_left_pct"), ("Right", "crop_right_pct"))
        ):
            cell = ctk.CTkFrame(crop_grid, fg_color="#1a2232", corner_radius=5)
            cell.grid(row=idx // 2, column=idx % 2, sticky="ew", padx=(0 if idx % 2 == 0 else 4, 0), pady=2)
            ctk.CTkLabel(cell, text=title, width=32, anchor="w", font=("DejaVu Sans", 10), text_color="#94a3b8").pack(
                side="left", padx=(6, 2), pady=3
            )
            ctk.CTkButton(
                cell,
                text="−",
                width=22,
                height=20,
                font=("DejaVu Sans", 11, "bold"),
                fg_color="#252f42",
                hover_color="#3b4759",
                command=lambda a=attr: self._step_crop(a, -1),
            ).pack(side="left", padx=1)
            v_lbl = ctk.CTkLabel(
                cell, text="0%", width=32, anchor="center", font=("DejaVu Sans Mono", 10, "bold"), text_color="#60a5fa"
            )
            v_lbl.pack(side="left", padx=1)
            ctk.CTkButton(
                cell,
                text="+",
                width=22,
                height=20,
                font=("DejaVu Sans", 11, "bold"),
                fg_color="#252f42",
                hover_color="#3b4759",
                command=lambda a=attr: self._step_crop(a, +1),
            ).pack(side="left", padx=(1, 4))
            self._crop_lbls[attr] = v_lbl

        ctk.CTkButton(
            c_crop,
            text="Reset All Crop Margins (0%)",
            height=22,
            font=("DejaVu Sans", 10),
            fg_color="#1f2937",
            hover_color="#334155",
            command=self._reset_all_crops,
        ).pack(fill="x", padx=8, pady=(2, 6))

        # ---- 5. Render & FFmpeg Export Settings ----
        c_ren = self._card("Render & Export Settings")
        self.render_res_seg = self._add_seg_row(
            c_ren,
            "Render Depth Res",
            [lbl for lbl, _ in RENDER_RES_SHORT],
            "inference_max_dim",
            value_mapper=lambda l: _val_for(RENDER_RES_SHORT, l),
            stacked=True,
        )
        self.tmode_seg = self._add_seg_row(
            c_ren, "Temporal", ["buffered", "unbuffered"], "temporal_mode"
        )
        _, self.window_slider, _, _ = self._add_slider(
            c_ren, "Render Window", 1, 16, d.window, "{:.0f} f", "window", steps=15
        )
        _, self.overlap_slider, _, _ = self._add_slider(
            c_ren, "Clip Overlap", 0, 8, d.overlap, "{:.0f} f", "overlap", steps=8
        )
        self.encoder_seg = self._add_seg_row(
            c_ren,
            "Encoder",
            [lbl for lbl, _ in ENCODER_SHORT],
            "encoder",
            value_mapper=lambda l: _val_for(ENCODER_SHORT, l),
        )
        _, self.crf_slider, _, _ = self._add_slider(
            c_ren, "CRF / CQ (lower=sharper)", 14, 28, d.crf, "{:.0f}", "crf", steps=14
        )
        self.skip_seg = self._add_seg_row(
            c_ren,
            "Frame Skip",
            ["1x", "2x", "3x", "4x"],
            "frame_skip",
            value_mapper=lambda s: int(s.rstrip("x")),
        )

        self.keep_audio_var = ctk.BooleanVar(value=d.keep_audio)
        self.save_depth_var = ctk.BooleanVar(value=d.save_depth_video)
        self.live_prev_var = ctk.BooleanVar(value=d.live_render_preview)
        self.auto_prev_var = ctk.BooleanVar(value=d.auto_preview)

        sw_grid = ctk.CTkFrame(c_ren, fg_color="transparent")
        sw_grid.pack(fill="x", padx=8, pady=(4, 6))
        for text, var, cb_name in (
            ("Preserve Original Audio", self.keep_audio_var, "keep_audio"),
            ("Also Save Depth Map MP4", self.save_depth_var, "save_depth_video"),
            ("Live Preview While Rendering", self.live_prev_var, "live_render_preview"),
            ("Auto-Scrub Preview", self.auto_prev_var, "auto_preview"),
        ):
            ctk.CTkSwitch(
                sw_grid,
                text=text,
                variable=var,
                font=("DejaVu Sans", 10),
                switch_width=30,
                switch_height=15,
                command=lambda v=var, n=cb_name: self._fire(n, bool(v.get())),
            ).pack(anchor="w", pady=2)

    # ------------------------------------------------------------------
    # Crop helpers
    # ------------------------------------------------------------------

    def _step_crop(self, attr: str, delta: int) -> None:
        cur = int(round(getattr(STATE.settings, attr, 0.0)))
        idx = 0
        best_dist = 999
        for i, val in enumerate(CROP_STEPS):
            if abs(val - cur) < best_dist:
                best_dist = abs(val - cur)
                idx = i
        nxt = CROP_STEPS[max(0, min(len(CROP_STEPS) - 1, idx + delta))]
        self._fire("crop", attr, float(nxt))

    def _reset_all_crops(self) -> None:
        for attr in ("crop_top_pct", "crop_bottom_pct", "crop_left_pct", "crop_right_pct"):
            self._fire("crop", attr, 0.0)

    # ------------------------------------------------------------------
    # Two-way sync from STATE.settings
    # ------------------------------------------------------------------

    def sync_from_settings(self, active_preset_idx: int | None = -1) -> None:
        """Refresh every control in the overlay from ``STATE.settings`` without firing callbacks."""
        if self._in_slider_cb:
            return
        self._syncing = True
        try:
            s = STATE.settings
            self.view_seg.set(s.preview_view if s.preview_view in ("SBS", "Anaglyph", "Depth", "Original") else "SBS")
            self.aspect_seg.set(_lbl_for(ASPECT_SHORT, s.fullscreen_aspect))
            self.format_seg.set(_lbl_for(FORMAT_SHORT, s.sbs_format))
            is_metric = s.depth_mode == "metric"
            self.depth_mode_seg.set("Metric IPD" if is_metric else "Adaptive")

            if is_metric:
                self.strength_box.pack_forget()
                if self.ipd_box.winfo_manager() != "pack":
                    self.ipd_box.pack(fill="x", padx=8, pady=(2, 3), after=self.depth_mode_seg.master)
            else:
                self.ipd_box.pack_forget()
                if self.strength_box.winfo_manager() != "pack":
                    self.strength_box.pack(fill="x", padx=8, pady=(2, 3), after=self.depth_mode_seg.master)

            self.strength_slider._set_val_ui(s.stereo_strength_pct)  # type: ignore[attr-defined]
            self.ipd_slider._set_val_ui(s.ipd_mm)  # type: ignore[attr-defined]
            self.popout_slider._set_val_ui(s.pop_out)  # type: ignore[attr-defined]
            self.gamma_slider._set_val_ui(s.depth_gamma)  # type: ignore[attr-defined]
            self.maxdisp_slider._set_val_ui(s.max_disparity_pct)  # type: ignore[attr-defined]

            self.fill_seg.set(_lbl_for(FILL_SHORT, s.fill_method))
            self.edge_seg.set(_lbl_for(EDGE_SHORT, s.edge_mode))
            self.warp_seg.set(_lbl_for(WARP_SHORT, s.warp_mode))

            ld = int(s.live_depth_dim)
            if ld not in LIVE_DEPTH_VALUES:
                ld = LIVE_DEPTH_VALUES[0]
            self.live_depth_seg.set(str(ld))
            lw = max(1, min(4, int(s.live_window_frames)))
            self.live_win_seg.set(f"{lw}f")
            self.prec_seg.set(s.precision if s.precision in ("auto", "fp16", "bf16", "fp32") else "fp16")

            for attr, lbl in self._crop_lbls.items():
                lbl.configure(text=f"{int(round(getattr(s, attr, 0.0)))}%")

            self.render_res_seg.set(_lbl_for(RENDER_RES_SHORT, int(s.inference_max_dim)))
            self.tmode_seg.set(s.temporal_mode if s.temporal_mode in ("buffered", "unbuffered") else "buffered")
            self.window_slider._set_val_ui(s.window)  # type: ignore[attr-defined]
            self.overlap_slider._set_val_ui(s.overlap)  # type: ignore[attr-defined]
            self.encoder_seg.set(_lbl_for(ENCODER_SHORT, s.encoder))
            self.crf_slider._set_val_ui(s.crf)  # type: ignore[attr-defined]
            fskip = max(1, min(4, int(s.frame_skip)))
            self.skip_seg.set(f"{fskip}x")

            self.keep_audio_var.set(bool(s.keep_audio))
            self.save_depth_var.set(bool(s.save_depth_video))
            self.live_prev_var.set(bool(s.live_render_preview))
            self.auto_prev_var.set(bool(s.auto_preview))

        finally:
            self._syncing = False
