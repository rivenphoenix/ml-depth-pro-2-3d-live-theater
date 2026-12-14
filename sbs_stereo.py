"""GPU-accelerated Depth Image-Based Rendering (DIBR) stereo SBS synthesizer.

Converts monocular RGB frames + Depth Pro 2 inverse depth maps into crisp,
temporally stable stereoscopic Side-by-Side (SBS) frames for VR/AR glasses
(XREAL, VITURE, Rokid, RayNeo, Meta Quest, Apple Vision Pro, etc.).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_COLS_F_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_COLS_L_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_GAUSS_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_GAUSS_HALF_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_PINNED_CANVAS_RING: dict[tuple[int, int], tuple[list[torch.Tensor], int]] = {}

# Edge-aware (RGB-guided) upsampling of low-res depth before warping. Snaps depth cliffs to the
# real object outline so filled disocclusion holes get clean edges instead of a stair-step pattern
# at the depth-map grid. ~0.1 ms at 1080p on an RTX 2060 Super. Set SBS_EDGE_AWARE_DEPTH=0 to
# fall back to the original plain bilinear upsample.
EDGE_AWARE_DEPTH_UPSAMPLE = os.environ.get("SBS_EDGE_AWARE_DEPTH", "1") != "0"
_JBU_SIGMA_R = 0.08  # color similarity (RGB in [0, 1])
_JBU_SIGMA_S = 0.9  # spatial falloff in low-res depth pixels
_JBU_EDGE_T = 0.04  # relative 2x2 depth range that counts as a depth edge

# Thin-object-safe disocclusion fill (fill_method "mirror", CUDA + Triton). Fixes the hole fill around
# thin foreground objects (poles, sign frames, railings):
#   * the splat also drops fold-over depth-ramp edge pixels (no stray fragments / sparkles at edges)
#   * a hole between two foreground objects (pole <-> board) takes its background from beyond the thin
#     object instead of blending the two foreground colours
#   * fringe erosion uses that background depth, so it never eats a thin foreground object
#   * the mirror copies only real background pixels at the hole's own depth: it walks past a pole
#     (and its 1 px fringe) instead of reflecting it, so there is no doubled pole and no per-row
#     mirror/stretch flip-flopping
# Same mirror look and the same light 3-pass in-hole smoothing as before, and faster than the original
# fill. Set SBS_THIN_OBJECT_FILL=0 to restore the previous splat + fill exactly.
THIN_OBJECT_FILL = os.environ.get("SBS_THIN_OBJECT_FILL", "1") != "0"
_THIN_RAMP_EPS = 0.02  # depth-ramp test for fold-over edge pixels (normalized z)
_THIN_CRACK_SPAN = 5.0  # <= this many px between same-depth neighbours = surface crack (interpolated)
_THIN_SAME_T = 0.035  # same-surface depth tolerance (as the original fill)
_THIN_GAP_MIN = 0.10  # fg<->fg gap: background must be this much farther than both sides ...
_THIN_GAP_RATIO = 0.5  # ... and the two sides this much closer to each other than to it
_THIN_TOL_NEAR = 0.08  # mirror source accepted if its z is in [zref - TOL_FAR, zref + TOL_NEAR]
_THIN_TOL_FAR = 0.12
_THIN_MAXWALK = 64  # max px walked into the background looking for a clean mirror source


def _smooth_holes_inner_only(
    out_rgb_b: torch.Tensor,
    hole_b: torch.Tensor,
    eff_z_b: torch.Tensor,
    passes: int = 3,
) -> torch.Tensor:
    """Original 3-pass depth-gated normalized Gaussian smoothing strictly inside disocclusion holes."""
    if passes <= 0:
        return out_rgb_b.clamp(0.0, 1.0)
    if _HAS_TRITON and out_rgb_b.is_cuda:
        return _smooth_holes_triton(out_rgb_b, hole_b.to(torch.uint8).contiguous(), eff_z_b.contiguous(), passes=passes)
    device = out_rgb_b.device
    use_half = out_rgb_b.is_cuda
    dtype = torch.float16 if use_half else torch.float32
    hole_z_map = torch.where(hole_b, eff_z_b, 1e9)
    local_bg_z = -F.max_pool2d(-hole_z_map.unsqueeze(1), kernel_size=3, stride=1, padding=1)[:, 0]
    allow_f = (hole_b | (eff_z_b <= local_bg_z + 0.06)).to(dtype).unsqueeze(1)
    k1, k3 = _get_gauss_kernels_half(device) if use_half else _get_gauss_kernels(device)
    weight_sum = F.conv2d(allow_f, k1, padding=1).clamp(min=1e-4)

    rgb_4d = out_rgb_b.to(dtype)
    hole_4d = hole_b.unsqueeze(1)
    for _ in range(int(passes)):
        blurred = F.conv2d(rgb_4d * allow_f, k3, padding=1, groups=3) / weight_sum
        rgb_4d = torch.where(hole_4d, blurred, rgb_4d)
    return rgb_4d.float().clamp(0.0, 1.0)


def _get_gauss_kernels_half(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    pair = _GAUSS_HALF_CACHE.get(key)
    if pair is None:
        k, k3 = _get_gauss_kernels(device)
        pair = (k.half(), k3.half())
        _GAUSS_HALF_CACHE[key] = pair
    return pair


def _get_pinned_canvas_slot(ch: int, cw: int) -> torch.Tensor:
    """Return next slot in a 4-buffer pinned host ring for race-free fast GPU->CPU transfer."""
    key = (ch, cw)
    entry = _PINNED_CANVAS_RING.get(key)
    if entry is None:
        # Keep only the active resolution cached so resizing doesn't leak host RAM
        _PINNED_CANVAS_RING.clear()
        ring = [torch.empty((ch, cw, 3), dtype=torch.uint8, pin_memory=True) for _ in range(4)]
        _PINNED_CANVAS_RING[key] = (ring, 1)
        return ring[0]
    ring, idx = entry
    slot = ring[idx]
    _PINNED_CANVAS_RING[key] = (ring, (idx + 1) % len(ring))
    return slot


if _HAS_TRITON:

    @triton.jit
    def _splat_pass1_zmax_kernel(
        SHIFT_ptr,
        Z_ptr,
        ZMAX_I32_ptr,
        H,
        W,
        CLIFF_THRESH,
        BLOCK_W: tl.constexpr,
    ):
        """Pass 1: flying-pixel cliff check + hardware int32 atomic_max Z-buffer."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W

        shift = tl.load(SHIFT_ptr + row_off + cols, mask=in_b, other=0.0)
        z = tl.load(Z_ptr + row_off + cols, mask=in_b, other=0.0)
        x_dst = cols.to(tl.float32) + shift

        if CLIFF_THRESH > 0.0:
            c_l = cols - 1
            c_r = cols + 1
            m_l = (c_l >= 0) & in_b
            m_r = (c_r < W) & in_b
            sh_l = tl.load(SHIFT_ptr + row_off + tl.maximum(c_l, 0), mask=m_l, other=0.0)
            sh_r = tl.load(SHIFT_ptr + row_off + tl.minimum(c_r, W - 1), mask=m_r, other=0.0)
            x_l = tl.where(m_l, c_l.to(tl.float32) + sh_l, x_dst - 1.0)
            x_r = tl.where(m_r, c_r.to(tl.float32) + sh_r, x_dst + 1.0)
            keep = in_b & (~(((x_dst - x_l) > CLIFF_THRESH) & ((x_r - x_dst) > CLIFF_THRESH)))
        else:
            keep = in_b

        x0_i = x_dst.to(tl.int32)
        x0 = tl.where(x_dst < x0_i.to(tl.float32), x0_i - 1, x0_i)
        x1 = x0 + 1

        z_i32 = (tl.maximum(z, 0.0) * 1000000.0).to(tl.int32)
        m0 = keep & (x0 >= 0) & (x0 < W)
        m1 = keep & (x1 >= 0) & (x1 < W)

        idx0 = tl.minimum(tl.maximum(x0, 0), W - 1)
        idx1 = tl.minimum(tl.maximum(x1, 0), W - 1)
        tl.atomic_max(ZMAX_I32_ptr + row_off + idx0, z_i32, mask=m0)
        tl.atomic_max(ZMAX_I32_ptr + row_off + idx1, z_i32, mask=m1)

    @triton.jit
    def _splat_pass2_accum_kernel(
        RGB_ptr,
        SHIFT_ptr,
        Z_ptr,
        ZMAX_I32_ptr,
        DEN_ptr,
        ZNUM_ptr,
        RNUM_ptr,
        GNUM_ptr,
        BNUM_ptr,
        H,
        W,
        Z_BETA,
        CLIFF_THRESH,
        RGB_SHARED: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Pass 2: depth-priority softmax subpixel accumulation (skips occluded background)."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        b = pid_row // H
        y = pid_row % H
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W

        shift = tl.load(SHIFT_ptr + row_off + cols, mask=in_b, other=0.0)
        z = tl.load(Z_ptr + row_off + cols, mask=in_b, other=0.0)
        x_dst = cols.to(tl.float32) + shift

        if CLIFF_THRESH > 0.0:
            c_l = cols - 1
            c_r = cols + 1
            m_l = (c_l >= 0) & in_b
            m_r = (c_r < W) & in_b
            sh_l = tl.load(SHIFT_ptr + row_off + tl.maximum(c_l, 0), mask=m_l, other=0.0)
            sh_r = tl.load(SHIFT_ptr + row_off + tl.minimum(c_r, W - 1), mask=m_r, other=0.0)
            x_l = tl.where(m_l, c_l.to(tl.float32) + sh_l, x_dst - 1.0)
            x_r = tl.where(m_r, c_r.to(tl.float32) + sh_r, x_dst + 1.0)
            keep = in_b & (~(((x_dst - x_l) > CLIFF_THRESH) & ((x_r - x_dst) > CLIFF_THRESH)))
        else:
            keep = in_b

        x0_i = x_dst.to(tl.int32)
        x0 = tl.where(x_dst < x0_i.to(tl.float32), x0_i - 1, x0_i)
        x1 = x0 + 1
        w1 = tl.minimum(tl.maximum(x_dst - x0.to(tl.float32), 0.0), 1.0)
        w0 = 1.0 - w1

        m0 = keep & (x0 >= 0) & (x0 < W)
        m1 = keep & (x1 >= 0) & (x1 < W)
        idx0 = tl.minimum(tl.maximum(x0, 0), W - 1)
        idx1 = tl.minimum(tl.maximum(x1, 0), W - 1)

        zmax0 = tl.load(ZMAX_I32_ptr + row_off + idx0, mask=m0, other=0).to(tl.float32) * 1e-6
        zmax1 = tl.load(ZMAX_I32_ptr + row_off + idx1, mask=m1, other=0).to(tl.float32) * 1e-6

        dz0 = tl.minimum(z - zmax0, 0.0)
        dz1 = tl.minimum(z - zmax1, 0.0)
        wt0 = tl.where(m0, w0 * tl.exp(Z_BETA * dz0), 0.0)
        wt1 = tl.where(m1, w1 * tl.exp(Z_BETA * dz1), 0.0)

        do0 = m0 & (wt0 > 1e-6)
        do1 = m1 & (wt1 > 1e-6)

        hw = H * W
        rgb_b = 0 if RGB_SHARED else b
        r_off = (rgb_b * 3 + 0) * hw + y * W
        g_off = (rgb_b * 3 + 1) * hw + y * W
        b_off = (rgb_b * 3 + 2) * hw + y * W
        r = tl.load(RGB_ptr + r_off + cols, mask=in_b, other=0.0)
        g = tl.load(RGB_ptr + g_off + cols, mask=in_b, other=0.0)
        bv = tl.load(RGB_ptr + b_off + cols, mask=in_b, other=0.0)

        tl.atomic_add(DEN_ptr + row_off + idx0, wt0, mask=do0)
        tl.atomic_add(DEN_ptr + row_off + idx1, wt1, mask=do1)
        tl.atomic_add(ZNUM_ptr + row_off + idx0, wt0 * z, mask=do0)
        tl.atomic_add(ZNUM_ptr + row_off + idx1, wt1 * z, mask=do1)
        tl.atomic_add(RNUM_ptr + row_off + idx0, wt0 * r, mask=do0)
        tl.atomic_add(RNUM_ptr + row_off + idx1, wt1 * r, mask=do1)
        tl.atomic_add(GNUM_ptr + row_off + idx0, wt0 * g, mask=do0)
        tl.atomic_add(GNUM_ptr + row_off + idx1, wt1 * g, mask=do1)
        tl.atomic_add(BNUM_ptr + row_off + idx0, wt0 * bv, mask=do0)
        tl.atomic_add(BNUM_ptr + row_off + idx1, wt1 * bv, mask=do1)

    @triton.jit
    def _splat_pass3_norm_sliver_kernel(
        DEN_ptr,
        ZNUM_ptr,
        RNUM_ptr,
        GNUM_ptr,
        BNUM_ptr,
        OUT_RGB_ptr,
        OUT_Z_ptr,
        OUT_VALID_ptr,
        H,
        W,
        BLOCK_W: tl.constexpr,
    ):
        """Pass 3: normalize + remove isolated 1-3px floating transition slivers in registers."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        b = pid_row // H
        y = pid_row % H
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W

        den = tl.load(DEN_ptr + row_off + cols, mask=in_b, other=0.0)
        valid = (den > 1e-4) & in_b

        if W > 8:
            hl1 = tl.load(DEN_ptr + row_off + tl.maximum(cols - 1, 0), mask=(cols >= 1) & in_b, other=1.0) <= 1e-4
            hl2 = tl.load(DEN_ptr + row_off + tl.maximum(cols - 2, 0), mask=(cols >= 2) & in_b, other=1.0) <= 1e-4
            hl3 = tl.load(DEN_ptr + row_off + tl.maximum(cols - 3, 0), mask=(cols >= 3) & in_b, other=1.0) <= 1e-4
            hr1 = tl.load(DEN_ptr + row_off + tl.minimum(cols + 1, W - 1), mask=(cols + 1 < W) & in_b, other=1.0) <= 1e-4
            hr2 = tl.load(DEN_ptr + row_off + tl.minimum(cols + 2, W - 1), mask=(cols + 2 < W) & in_b, other=1.0) <= 1e-4
            hr3 = tl.load(DEN_ptr + row_off + tl.minimum(cols + 3, W - 1), mask=(cols + 3 < W) & in_b, other=1.0) <= 1e-4
            valid = valid & (~((hl1 | hl2 | hl3) & (hr1 | hr2 | hr3)))

        inv_den = 1.0 / tl.maximum(den, 1e-4)
        z_out = tl.where(valid, tl.load(ZNUM_ptr + row_off + cols, mask=in_b, other=0.0) * inv_den, -1e9)
        r_out = tl.where(valid, tl.load(RNUM_ptr + row_off + cols, mask=in_b, other=0.0) * inv_den, 0.0)
        g_out = tl.where(valid, tl.load(GNUM_ptr + row_off + cols, mask=in_b, other=0.0) * inv_den, 0.0)
        b_out = tl.where(valid, tl.load(BNUM_ptr + row_off + cols, mask=in_b, other=0.0) * inv_den, 0.0)

        hw = H * W
        tl.store(OUT_RGB_ptr + (b * 3 + 0) * hw + y * W + cols, r_out, mask=in_b)
        tl.store(OUT_RGB_ptr + (b * 3 + 1) * hw + y * W + cols, g_out, mask=in_b)
        tl.store(OUT_RGB_ptr + (b * 3 + 2) * hw + y * W + cols, b_out, mask=in_b)
        tl.store(OUT_Z_ptr + row_off + cols, z_out, mask=in_b)
        tl.store(OUT_VALID_ptr + row_off + cols, valid.to(tl.uint8), mask=in_b)

    @triton.jit
    def _fill_pass1_cliff_kernel(
        Z_ptr,
        VALID_ptr,
        CLIFF_Z_ptr,
        H,
        W,
        BLOCK_W: tl.constexpr,
    ):
        """Pass 1: tile-early-exit nearest-valid scan -> background depth of true cliff holes."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W

        valid = (tl.load(VALID_ptr + row_off + cols, mask=in_b, other=1) != 0) & in_b
        is_hole = (~valid) & in_b
        if tl.sum(is_hole.to(tl.int32), axis=0) == 0:
            tl.store(CLIFF_Z_ptr + row_off + cols, tl.full([BLOCK_W], 1e9, dtype=tl.float32), mask=in_b)
            return

        left_idx = tl.where(valid, cols, -1)
        right_idx = tl.where(valid, cols, W)
        need_l = is_hole
        need_r = is_hole
        dist = 1
        while (tl.sum((need_l | need_r).to(tl.int32), axis=0) > 0) & (dist < W):
            cl = cols - dist
            ml = need_l & (cl >= 0)
            vl = (tl.load(VALID_ptr + row_off + tl.maximum(cl, 0), mask=ml, other=0) != 0) & ml
            left_idx = tl.where(vl, cl, left_idx)
            need_l = need_l & (~vl) & (cl > 0)

            cr = cols + dist
            mr = need_r & (cr < W)
            vr = (tl.load(VALID_ptr + row_off + tl.minimum(cr, W - 1), mask=mr, other=0) != 0) & mr
            right_idx = tl.where(vr, cr, right_idx)
            need_r = need_r & (~vr) & (cr < W - 1)
            dist += 1

        has_left = left_idx >= 0
        has_right = right_idx < W
        left_safe = tl.minimum(tl.maximum(left_idx, 0), W - 1)
        right_safe = tl.minimum(tl.maximum(right_idx, 0), W - 1)

        z_left = tl.where(has_left, tl.load(Z_ptr + row_off + left_safe, mask=is_hole & has_left, other=1e9), 1e9)
        z_right = tl.where(has_right, tl.load(Z_ptr + row_off + right_safe, mask=is_hole & has_right, other=1e9), 1e9)
        z_bg = tl.where(z_left <= z_right, z_left, z_right)
        z_bg = tl.where(z_bg > 1e8, 0.0, z_bg)
        same_surface = has_left & has_right & (tl.abs(z_left - z_right) < 0.035)
        cliff_hole = is_hole & (~same_surface)
        cliff_z = tl.where(cliff_hole, z_bg, 1e9)
        tl.store(CLIFF_Z_ptr + row_off + cols, cliff_z, mask=in_b)

    @triton.jit
    def _fill_pass2_erode_kernel(
        Z_ptr,
        VALID_ptr,
        CLIFF_Z_ptr,
        VALID_OUT_ptr,
        H,
        W,
        BLOCK_W: tl.constexpr,
    ):
        """Pass 2: erode 4px into background side of true cliff holes to remove edge fringes."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W

        valid = (tl.load(VALID_ptr + row_off + cols, mask=in_b, other=0) != 0) & in_b
        wz = tl.load(Z_ptr + row_off + cols, mask=in_b, other=-1e9)

        near_z = tl.full([BLOCK_W], 1e9, dtype=tl.float32)
        for d in range(-4, 5):
            c_d = cols + d
            m_d = (c_d >= 0) & (c_d < W) & in_b
            cz_d = tl.load(
                CLIFF_Z_ptr + row_off + tl.minimum(tl.maximum(c_d, 0), W - 1),
                mask=m_d,
                other=1e9,
            )
            near_z = tl.minimum(near_z, cz_d)

        bg_fringe = valid & (near_z < 1e8) & (wz <= near_z + 0.08)
        valid_eroded = valid & (~bg_fringe)
        tl.store(VALID_OUT_ptr + row_off + cols, valid_eroded.to(tl.uint8), mask=in_b)

    @triton.jit
    def _fill_pass3_reconstruct_kernel(
        RGB_ptr,
        Z_ptr,
        VALID_ptr,
        OUT_RGB_ptr,
        OUT_EFFZ_ptr,
        OUT_HOLE_ptr,
        H,
        W,
        USE_MIRROR: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Pass 3: re-scan eroded valid mask + background-guarded mirror/stretch/interp fill."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        b = pid_row // H
        y = pid_row % H
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W
        hw = H * W

        valid = (tl.load(VALID_ptr + row_off + cols, mask=in_b, other=1) != 0) & in_b
        wz = tl.load(Z_ptr + row_off + cols, mask=in_b, other=-1e9)
        is_hole = (~valid) & in_b

        if tl.sum(is_hole.to(tl.int32), axis=0) == 0:
            for ch in range(0, 3):
                c_off = (b * 3 + ch) * hw + y * W
                tl.store(OUT_RGB_ptr + c_off + cols, tl.load(RGB_ptr + c_off + cols, mask=in_b, other=0.0), mask=in_b)
            tl.store(OUT_EFFZ_ptr + row_off + cols, wz, mask=in_b)
            tl.store(OUT_HOLE_ptr + row_off + cols, tl.zeros([BLOCK_W], dtype=tl.uint8), mask=in_b)
            return

        left_idx = tl.where(valid, cols, -1)
        right_idx = tl.where(valid, cols, W)
        need_l = is_hole
        need_r = is_hole
        dist = 1
        while (tl.sum((need_l | need_r).to(tl.int32), axis=0) > 0) & (dist < W):
            cl = cols - dist
            ml = need_l & (cl >= 0)
            vl = (tl.load(VALID_ptr + row_off + tl.maximum(cl, 0), mask=ml, other=0) != 0) & ml
            left_idx = tl.where(vl, cl, left_idx)
            need_l = need_l & (~vl) & (cl > 0)

            cr = cols + dist
            mr = need_r & (cr < W)
            vr = (tl.load(VALID_ptr + row_off + tl.minimum(cr, W - 1), mask=mr, other=0) != 0) & mr
            right_idx = tl.where(vr, cr, right_idx)
            need_r = need_r & (~vr) & (cr < W - 1)
            dist += 1

        has_left = left_idx >= 0
        has_right = right_idx < W
        left_safe = tl.minimum(tl.maximum(left_idx, 0), W - 1)
        right_safe = tl.minimum(tl.maximum(right_idx, 0), W - 1)

        z_left = tl.where(has_left, tl.load(Z_ptr + row_off + left_safe, mask=in_b, other=1e9), 1e9)
        z_right = tl.where(has_right, tl.load(Z_ptr + row_off + right_safe, mask=in_b, other=1e9), 1e9)
        use_left = z_left <= z_right
        z_bg = tl.where(use_left, z_left, z_right)
        z_bg = tl.where(z_bg > 1e8, 0.0, z_bg)
        same_surface = has_left & has_right & (tl.abs(z_left - z_right) < 0.035)

        if USE_MIRROR:
            dist_l = cols - left_idx
            dist_r = right_idx - cols
            mirror_col = tl.where(
                use_left,
                tl.minimum(tl.maximum(left_idx - dist_l, 0), W - 1),
                tl.minimum(tl.maximum(right_idx + dist_r, 0), W - 1),
            )
            edge_col = tl.where(use_left, left_safe, right_safe)
            m_valid = tl.load(VALID_ptr + row_off + mirror_col, mask=in_b, other=0) != 0
            m_z = tl.load(Z_ptr + row_off + mirror_col, mask=in_b, other=-1e9)
            mirror_ok = m_valid & (m_z <= z_bg + 0.05)
            src_col = tl.where(mirror_ok, mirror_col, edge_col)
        else:
            src_col = tl.where(use_left, left_safe, right_safe)

        span = tl.maximum(right_idx - left_idx, 1).to(tl.float32)
        t = tl.minimum(tl.maximum((cols - left_idx).to(tl.float32) / span, 0.0), 1.0)

        for ch in range(0, 3):
            c_off = (b * 3 + ch) * hw + y * W
            orig_c = tl.load(RGB_ptr + c_off + cols, mask=in_b, other=0.0)
            l_c = tl.load(RGB_ptr + c_off + left_safe, mask=in_b, other=0.0)
            r_c = tl.load(RGB_ptr + c_off + right_safe, mask=in_b, other=0.0)
            interp_c = l_c * (1.0 - t) + r_c * t
            bg_c = tl.load(RGB_ptr + c_off + src_col, mask=in_b, other=0.0)
            fill_c = tl.where(same_surface, interp_c, bg_c)
            out_c = tl.where(valid, orig_c, fill_c)
            tl.store(OUT_RGB_ptr + c_off + cols, out_c, mask=in_b)

        eff_z = tl.where(valid, wz, z_bg)
        tl.store(OUT_EFFZ_ptr + row_off + cols, eff_z, mask=in_b)
        tl.store(OUT_HOLE_ptr + row_off + cols, is_hole.to(tl.uint8), mask=in_b)

    @triton.jit
    def _smooth_holes_pass_kernel(
        IN_RGB_ptr,
        OUT_RGB_ptr,
        HOLE_ptr,
        EFFZ_ptr,
        H,
        W,
        BLOCK_W: tl.constexpr,
    ):
        """Single depth-gated 3x3 Gaussian pass strictly inside holes (early-exits hole-free tiles)."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        b = pid_row // H
        y = pid_row % H
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W

        is_hole = (tl.load(HOLE_ptr + row_off + cols, mask=in_b, other=0) != 0) & in_b
        hw = H * W
        c0_off = (b * 3 + 0) * hw + y * W
        c1_off = (b * 3 + 1) * hw + y * W
        c2_off = (b * 3 + 2) * hw + y * W

        if tl.sum(is_hole.to(tl.int32), axis=0) == 0:
            tl.store(OUT_RGB_ptr + c0_off + cols, tl.load(IN_RGB_ptr + c0_off + cols, mask=in_b, other=0.0), mask=in_b)
            tl.store(OUT_RGB_ptr + c1_off + cols, tl.load(IN_RGB_ptr + c1_off + cols, mask=in_b, other=0.0), mask=in_b)
            tl.store(OUT_RGB_ptr + c2_off + cols, tl.load(IN_RGB_ptr + c2_off + cols, mask=in_b, other=0.0), mask=in_b)
            return

        my_z = tl.load(EFFZ_ptr + row_off + cols, mask=in_b, other=0.0)
        acc_r = tl.zeros([BLOCK_W], dtype=tl.float32)
        acc_g = tl.zeros([BLOCK_W], dtype=tl.float32)
        acc_b = tl.zeros([BLOCK_W], dtype=tl.float32)
        w_sum = tl.zeros([BLOCK_W], dtype=tl.float32)

        for dy in range(-1, 2):
            ny = y + dy
            valid_y = (ny >= 0) & (ny < H)
            ny_c = tl.minimum(tl.maximum(ny, 0), H - 1)
            wy = tl.where(dy == 0, 2.0, 1.0)
            for dx in range(-1, 2):
                nx = cols + dx
                valid_xy = valid_y & (nx >= 0) & (nx < W) & in_b
                nx_c = tl.minimum(tl.maximum(nx, 0), W - 1)
                wx = tl.where(dx == 0, 2.0, 1.0)
                kw = wx * wy

                n_row = (b * H + ny_c) * W
                n_hole = tl.load(HOLE_ptr + n_row + nx_c, mask=valid_xy, other=0) != 0
                n_z = tl.load(EFFZ_ptr + n_row + nx_c, mask=valid_xy, other=1e9)
                allow = valid_xy & (n_hole | (n_z <= my_z + 0.06))
                w_eff = tl.where(allow, kw, 0.0)
                w_sum += w_eff

                nc0 = (b * 3 + 0) * hw + ny_c * W
                nc1 = (b * 3 + 1) * hw + ny_c * W
                nc2 = (b * 3 + 2) * hw + ny_c * W
                acc_r += w_eff * tl.load(IN_RGB_ptr + nc0 + nx_c, mask=valid_xy, other=0.0)
                acc_g += w_eff * tl.load(IN_RGB_ptr + nc1 + nx_c, mask=valid_xy, other=0.0)
                acc_b += w_eff * tl.load(IN_RGB_ptr + nc2 + nx_c, mask=valid_xy, other=0.0)

        inv_w = 1.0 / tl.maximum(w_sum, 1e-4)
        orig_r = tl.load(IN_RGB_ptr + c0_off + cols, mask=in_b, other=0.0)
        orig_g = tl.load(IN_RGB_ptr + c1_off + cols, mask=in_b, other=0.0)
        orig_b = tl.load(IN_RGB_ptr + c2_off + cols, mask=in_b, other=0.0)

        out_r = tl.minimum(tl.maximum(tl.where(is_hole, acc_r * inv_w, orig_r), 0.0), 1.0)
        out_g = tl.minimum(tl.maximum(tl.where(is_hole, acc_g * inv_w, orig_g), 0.0), 1.0)
        out_b = tl.minimum(tl.maximum(tl.where(is_hole, acc_b * inv_w, orig_b), 0.0), 1.0)
        tl.store(OUT_RGB_ptr + c0_off + cols, out_r, mask=in_b)
        tl.store(OUT_RGB_ptr + c1_off + cols, out_g, mask=in_b)
        tl.store(OUT_RGB_ptr + c2_off + cols, out_b, mask=in_b)

    @triton.jit
    def _pack_sbs_u8_kernel(
        L_ptr,
        R_ptr,
        OUT_ptr,
        H,
        W,
        HALF_W,
        CW,
        OX,
        BLOCK_W: tl.constexpr,
    ):
        """Pack (3, H, W) float32 L & R directly into (H, CW, 3) uint8 active strip in one pass."""
        pid_x = tl.program_id(0)
        y = tl.program_id(1)
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        hw = H * W
        row_in = y * W + cols

        lr = (tl.minimum(tl.maximum(tl.load(L_ptr + 0 * hw + row_in, mask=in_b, other=0.0), 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8)
        lg = (tl.minimum(tl.maximum(tl.load(L_ptr + 1 * hw + row_in, mask=in_b, other=0.0), 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8)
        lb = (tl.minimum(tl.maximum(tl.load(L_ptr + 2 * hw + row_in, mask=in_b, other=0.0), 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8)

        rr = (tl.minimum(tl.maximum(tl.load(R_ptr + 0 * hw + row_in, mask=in_b, other=0.0), 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8)
        rg = (tl.minimum(tl.maximum(tl.load(R_ptr + 1 * hw + row_in, mask=in_b, other=0.0), 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8)
        rb = (tl.minimum(tl.maximum(tl.load(R_ptr + 2 * hw + row_in, mask=in_b, other=0.0), 0.0), 1.0) * 255.0 + 0.5).to(tl.uint8)

        out_l = (y * CW + (OX + cols)) * 3
        out_r = (y * CW + (HALF_W + OX + cols)) * 3
        tl.store(OUT_ptr + out_l + 0, lr, mask=in_b)
        tl.store(OUT_ptr + out_l + 1, lg, mask=in_b)
        tl.store(OUT_ptr + out_l + 2, lb, mask=in_b)
        tl.store(OUT_ptr + out_r + 0, rr, mask=in_b)
        tl.store(OUT_ptr + out_r + 1, rg, mask=in_b)
        tl.store(OUT_ptr + out_r + 2, rb, mask=in_b)

    @triton.jit
    def _jbu_depth_upsample_kernel(
        DL_ptr,
        GL_ptr,
        I_ptr,
        OUT_ptr,
        H,
        W,
        HL,
        WL,
        SX,
        SY,
        INV2SR2,
        INV2SS2,
        EDGE_T,
        BLOCK_W: tl.constexpr,
    ):
        """Edge-aware (joint bilateral) low-res inverse-depth upsample guided by full-res RGB.

        Smooth regions: exact bilinear (same as F.interpolate align_corners=False).
        Depth edges (2x2 range > EDGE_T relative): 3x3 low-res taps weighted by spatial Gaussian x
        color similarity to the full-res pixel, so the depth cliff snaps to the real RGB outline
        instead of the blocky low-res grid (removes stair-stepped hole/silhouette edges).
        Tiles with no depth edge early-exit after the bilinear pass.
        """
        pid_x = tl.program_id(0)
        y = tl.program_id(1)
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        hw = H * W
        hwl = HL * WL

        u = (cols.to(tl.float32) + 0.5) * SX - 0.5
        v = (y.to(tl.float32) + 0.5) * SY - 0.5

        # Exact bilinear baseline
        uc = tl.maximum(u, 0.0)
        vc = tl.maximum(v, 0.0)
        x0 = tl.minimum(uc.to(tl.int32), WL - 1)
        y0 = tl.minimum(vc.to(tl.int32), HL - 1)
        x1 = tl.minimum(x0 + 1, WL - 1)
        y1 = tl.minimum(y0 + 1, HL - 1)
        fx = uc - x0.to(tl.float32)
        fy = vc - y0.to(tl.float32)
        d00 = tl.load(DL_ptr + y0 * WL + x0, mask=in_b, other=0.0)
        d01 = tl.load(DL_ptr + y0 * WL + x1, mask=in_b, other=0.0)
        d10 = tl.load(DL_ptr + y1 * WL + x0, mask=in_b, other=0.0)
        d11 = tl.load(DL_ptr + y1 * WL + x1, mask=in_b, other=0.0)
        bil = (d00 * (1.0 - fx) + d01 * fx) * (1.0 - fy) + (d10 * (1.0 - fx) + d11 * fx) * fy

        dmax = tl.maximum(tl.maximum(d00, d01), tl.maximum(d10, d11))
        dmin = tl.minimum(tl.minimum(d00, d01), tl.minimum(d10, d11))
        edge = in_b & ((dmax - dmin) > EDGE_T * tl.maximum(dmax, 1e-6))
        if tl.sum(edge.to(tl.int32), axis=0) == 0:
            tl.store(OUT_ptr + y * W + cols, bil, mask=in_b)
            return

        r = tl.load(I_ptr + 0 * hw + y * W + cols, mask=edge, other=0.0)
        g = tl.load(I_ptr + 1 * hw + y * W + cols, mask=edge, other=0.0)
        b = tl.load(I_ptr + 2 * hw + y * W + cols, mask=edge, other=0.0)
        cu = (u + 0.5).to(tl.int32)
        cv = (v + 0.5).to(tl.int32)
        acc = tl.zeros([BLOCK_W], dtype=tl.float32)
        wsum = tl.zeros([BLOCK_W], dtype=tl.float32)
        for dj in tl.static_range(-1, 2):
            jy = cv + dj
            jyc = tl.minimum(tl.maximum(jy, 0), HL - 1)
            dyf = v - jy.to(tl.float32)
            wy = tl.exp(-dyf * dyf * INV2SS2)
            for di in tl.static_range(-1, 2):
                jx = cu + di
                jxc = tl.minimum(tl.maximum(jx, 0), WL - 1)
                dxf = u - jx.to(tl.float32)
                ws = wy * tl.exp(-dxf * dxf * INV2SS2)
                off = jyc * WL + jxc
                d = tl.load(DL_ptr + off, mask=edge, other=0.0)
                gr = tl.load(GL_ptr + off, mask=edge, other=0.0)
                gg = tl.load(GL_ptr + hwl + off, mask=edge, other=0.0)
                gb = tl.load(GL_ptr + 2 * hwl + off, mask=edge, other=0.0)
                dr = r - gr
                dg = g - gg
                db = b - gb
                wgt = ws * (tl.exp(-(dr * dr + dg * dg + db * db) * INV2SR2) + 1e-5)
                acc += wgt * d
                wsum += wgt
        jbu = acc / tl.maximum(wsum, 1e-20)
        tl.store(OUT_ptr + y * W + cols, tl.where(edge, jbu, bil), mask=in_b)

    # ---------------------------------------------------------------- thin-object-safe splat + fill
    @triton.jit
    def _thin_splat_pass1_kernel(
        SHIFT_ptr,
        Z_ptr,
        ZMAX_I32_ptr,
        KEEP_ptr,
        H,
        W,
        CLIFF_THRESH,
        RAMP_EPS,
        BLOCK_W: tl.constexpr,
    ):
        """Pass 1: flying-pixel + fold-over depth-ramp test (stored as KEEP) + int32 atomic_max Z-buffer."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W

        shift = tl.load(SHIFT_ptr + row_off + cols, mask=in_b, other=0.0)
        z = tl.load(Z_ptr + row_off + cols, mask=in_b, other=0.0)
        x_dst = cols.to(tl.float32) + shift
        keep = in_b
        if CLIFF_THRESH > 0.0:
            c_l = cols - 1
            c_r = cols + 1
            m_l = (c_l >= 0) & in_b
            m_r = (c_r < W) & in_b
            sh_l = tl.load(SHIFT_ptr + row_off + tl.maximum(c_l, 0), mask=m_l, other=0.0)
            sh_r = tl.load(SHIFT_ptr + row_off + tl.minimum(c_r, W - 1), mask=m_r, other=0.0)
            x_l = tl.where(m_l, c_l.to(tl.float32) + sh_l, x_dst - 1.0)
            x_r = tl.where(m_r, c_r.to(tl.float32) + sh_r, x_dst + 1.0)
            dl = x_dst - x_l
            dr = x_r - x_dst
            fly = (dl > CLIFF_THRESH) & (dr > CLIFF_THRESH)
            if RAMP_EPS > 0.0:
                # A pixel whose depth lies between its two neighbours' with a big jump on both sides is a
                # mixed edge pixel. Stretch-side ones are caught above; fold-over ones used to land a few px
                # off in front of the background (sparkles / diagonal fragments next to thin objects).
                z_l = tl.load(Z_ptr + row_off + tl.maximum(c_l, 0), mask=m_l, other=0.0)
                z_r = tl.load(Z_ptr + row_off + tl.minimum(c_r, W - 1), mask=m_r, other=0.0)
                ramp = ((z > z_l + RAMP_EPS) & (z < z_r - RAMP_EPS)) | ((z < z_l - RAMP_EPS) & (z > z_r + RAMP_EPS))
                jump = (tl.abs(dl) > CLIFF_THRESH) & (tl.abs(dr) > CLIFF_THRESH)
                fly = fly | (ramp & jump & m_l & m_r)
            keep = in_b & (~fly)
        tl.store(KEEP_ptr + row_off + cols, keep.to(tl.uint8), mask=in_b)

        x0_i = x_dst.to(tl.int32)
        x0 = tl.where(x_dst < x0_i.to(tl.float32), x0_i - 1, x0_i)
        x1 = x0 + 1
        z_i32 = (tl.maximum(z, 0.0) * 1000000.0).to(tl.int32)
        m0 = keep & (x0 >= 0) & (x0 < W)
        m1 = keep & (x1 >= 0) & (x1 < W)
        idx0 = tl.minimum(tl.maximum(x0, 0), W - 1)
        idx1 = tl.minimum(tl.maximum(x1, 0), W - 1)
        tl.atomic_max(ZMAX_I32_ptr + row_off + idx0, z_i32, mask=m0)
        tl.atomic_max(ZMAX_I32_ptr + row_off + idx1, z_i32, mask=m1)

    @triton.jit
    def _thin_splat_pass2_kernel(
        RGB_ptr,
        SHIFT_ptr,
        Z_ptr,
        ZMAX_I32_ptr,
        KEEP_ptr,
        DEN_ptr,
        ZNUM_ptr,
        RNUM_ptr,
        GNUM_ptr,
        BNUM_ptr,
        H,
        W,
        Z_BETA,
        RGB_SHARED: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Pass 2: depth-priority softmax subpixel accumulation (keep mask from pass 1)."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        b = pid_row // H
        y = pid_row % H
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W

        shift = tl.load(SHIFT_ptr + row_off + cols, mask=in_b, other=0.0)
        z = tl.load(Z_ptr + row_off + cols, mask=in_b, other=0.0)
        x_dst = cols.to(tl.float32) + shift
        keep = (tl.load(KEEP_ptr + row_off + cols, mask=in_b, other=0) != 0) & in_b

        x0_i = x_dst.to(tl.int32)
        x0 = tl.where(x_dst < x0_i.to(tl.float32), x0_i - 1, x0_i)
        x1 = x0 + 1
        w1 = tl.minimum(tl.maximum(x_dst - x0.to(tl.float32), 0.0), 1.0)
        w0 = 1.0 - w1
        m0 = keep & (x0 >= 0) & (x0 < W)
        m1 = keep & (x1 >= 0) & (x1 < W)
        idx0 = tl.minimum(tl.maximum(x0, 0), W - 1)
        idx1 = tl.minimum(tl.maximum(x1, 0), W - 1)

        zmax0 = tl.load(ZMAX_I32_ptr + row_off + idx0, mask=m0, other=0).to(tl.float32) * 1e-6
        zmax1 = tl.load(ZMAX_I32_ptr + row_off + idx1, mask=m1, other=0).to(tl.float32) * 1e-6
        dz0 = tl.minimum(z - zmax0, 0.0)
        dz1 = tl.minimum(z - zmax1, 0.0)
        wt0 = tl.where(m0, w0 * tl.exp(Z_BETA * dz0), 0.0)
        wt1 = tl.where(m1, w1 * tl.exp(Z_BETA * dz1), 0.0)
        do0 = m0 & (wt0 > 1e-6)
        do1 = m1 & (wt1 > 1e-6)

        hw = H * W
        rgb_b = 0 if RGB_SHARED else b
        r = tl.load(RGB_ptr + (rgb_b * 3 + 0) * hw + y * W + cols, mask=in_b, other=0.0)
        g = tl.load(RGB_ptr + (rgb_b * 3 + 1) * hw + y * W + cols, mask=in_b, other=0.0)
        bv = tl.load(RGB_ptr + (rgb_b * 3 + 2) * hw + y * W + cols, mask=in_b, other=0.0)

        tl.atomic_add(DEN_ptr + row_off + idx0, wt0, mask=do0)
        tl.atomic_add(DEN_ptr + row_off + idx1, wt1, mask=do1)
        tl.atomic_add(ZNUM_ptr + row_off + idx0, wt0 * z, mask=do0)
        tl.atomic_add(ZNUM_ptr + row_off + idx1, wt1 * z, mask=do1)
        tl.atomic_add(RNUM_ptr + row_off + idx0, wt0 * r, mask=do0)
        tl.atomic_add(RNUM_ptr + row_off + idx1, wt1 * r, mask=do1)
        tl.atomic_add(GNUM_ptr + row_off + idx0, wt0 * g, mask=do0)
        tl.atomic_add(GNUM_ptr + row_off + idx1, wt1 * g, mask=do1)
        tl.atomic_add(BNUM_ptr + row_off + idx0, wt0 * bv, mask=do0)
        tl.atomic_add(BNUM_ptr + row_off + idx1, wt1 * bv, mask=do1)

    @triton.jit
    def _thin_splat_pass3_dual_kernel(
        DEN_ptr,
        ZNUM_ptr,
        RNUM_ptr,
        GNUM_ptr,
        BNUM_ptr,
        OUT_RGB_ptr,
        OUT_RGB2_ptr,
        OUT_Z_ptr,
        OUT_VALID_ptr,
        H,
        W,
        BLOCK_W: tl.constexpr,
    ):
        """Pass 3 (same as _splat_pass3_norm_sliver_kernel) also writing RGB to a second buffer, so the
        in-hole smoothing can ping-pong without a full-frame copy."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        b = pid_row // H
        y = pid_row % H
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W

        den = tl.load(DEN_ptr + row_off + cols, mask=in_b, other=0.0)
        valid = (den > 1e-4) & in_b
        if W > 8:
            hl1 = tl.load(DEN_ptr + row_off + tl.maximum(cols - 1, 0), mask=(cols >= 1) & in_b, other=1.0) <= 1e-4
            hl2 = tl.load(DEN_ptr + row_off + tl.maximum(cols - 2, 0), mask=(cols >= 2) & in_b, other=1.0) <= 1e-4
            hl3 = tl.load(DEN_ptr + row_off + tl.maximum(cols - 3, 0), mask=(cols >= 3) & in_b, other=1.0) <= 1e-4
            hr1 = tl.load(DEN_ptr + row_off + tl.minimum(cols + 1, W - 1), mask=(cols + 1 < W) & in_b, other=1.0) <= 1e-4
            hr2 = tl.load(DEN_ptr + row_off + tl.minimum(cols + 2, W - 1), mask=(cols + 2 < W) & in_b, other=1.0) <= 1e-4
            hr3 = tl.load(DEN_ptr + row_off + tl.minimum(cols + 3, W - 1), mask=(cols + 3 < W) & in_b, other=1.0) <= 1e-4
            valid = valid & (~((hl1 | hl2 | hl3) & (hr1 | hr2 | hr3)))

        inv_den = 1.0 / tl.maximum(den, 1e-4)
        z_out = tl.where(valid, tl.load(ZNUM_ptr + row_off + cols, mask=in_b, other=0.0) * inv_den, -1e9)
        r_out = tl.where(valid, tl.load(RNUM_ptr + row_off + cols, mask=in_b, other=0.0) * inv_den, 0.0)
        g_out = tl.where(valid, tl.load(GNUM_ptr + row_off + cols, mask=in_b, other=0.0) * inv_den, 0.0)
        b_out = tl.where(valid, tl.load(BNUM_ptr + row_off + cols, mask=in_b, other=0.0) * inv_den, 0.0)

        hw = H * W
        o0 = (b * 3 + 0) * hw + y * W + cols
        o1 = (b * 3 + 1) * hw + y * W + cols
        o2 = (b * 3 + 2) * hw + y * W + cols
        tl.store(OUT_RGB_ptr + o0, r_out, mask=in_b)
        tl.store(OUT_RGB_ptr + o1, g_out, mask=in_b)
        tl.store(OUT_RGB_ptr + o2, b_out, mask=in_b)
        tl.store(OUT_RGB2_ptr + o0, r_out, mask=in_b)
        tl.store(OUT_RGB2_ptr + o1, g_out, mask=in_b)
        tl.store(OUT_RGB2_ptr + o2, b_out, mask=in_b)
        tl.store(OUT_Z_ptr + row_off + cols, z_out, mask=in_b)
        tl.store(OUT_VALID_ptr + row_off + cols, valid.to(tl.uint8), mask=in_b)

    @triton.jit
    def _thin_scan_core(Z_ptr, VALID_ptr, row_off, cols, valid, is_hole, W, CRACK_SPAN, SAME_T, GAP_MIN, GAP_RATIO):
        """Nearest valid L/R + background reference depth per hole pixel.

        A hole whose two neighbours are both foreground at similar depth (e.g. between a thin pole and a
        board) gets the depth of the farther background found just beyond them (sparse probe), so it is
        filled from real background instead of the two foreground colours.
        """
        left_idx = tl.where(valid, cols, -1)
        right_idx = tl.where(valid, cols, W)
        need_l = is_hole
        need_r = is_hole
        dist = 1
        while (tl.sum((need_l | need_r).to(tl.int32), axis=0) > 0) & (dist < W):
            cl = cols - dist
            ml = need_l & (cl >= 0)
            vl = (tl.load(VALID_ptr + row_off + tl.maximum(cl, 0), mask=ml, other=0) != 0) & ml
            left_idx = tl.where(vl, cl, left_idx)
            need_l = need_l & (~vl) & (cl > 0)
            cr = cols + dist
            mr = need_r & (cr < W)
            vr = (tl.load(VALID_ptr + row_off + tl.minimum(cr, W - 1), mask=mr, other=0) != 0) & mr
            right_idx = tl.where(vr, cr, right_idx)
            need_r = need_r & (~vr) & (cr < W - 1)
            dist += 1

        has_l = is_hole & (left_idx >= 0)
        has_r = is_hole & (right_idx < W)
        li = tl.minimum(tl.maximum(left_idx, 0), W - 1)
        ri = tl.minimum(tl.maximum(right_idx, 0), W - 1)
        zl = tl.where(has_l, tl.load(Z_ptr + row_off + li, mask=has_l, other=1e9), 1e9)
        zr = tl.where(has_r, tl.load(Z_ptr + row_off + ri, mask=has_r, other=1e9), 1e9)
        z_lo = tl.minimum(zl, zr)
        zmin = z_lo
        for k in range(0, 8):
            off = 3 + 5 * k
            cl = left_idx - off
            ml = has_l & (cl >= 0)
            vl = (tl.load(VALID_ptr + row_off + tl.maximum(cl, 0), mask=ml, other=0) != 0) & ml
            zl_k = tl.load(Z_ptr + row_off + tl.maximum(cl, 0), mask=vl, other=1e9)
            zmin = tl.minimum(zmin, tl.where(vl, zl_k, 1e9))
            cr = right_idx + off
            mr = has_r & (cr < W)
            vr = (tl.load(VALID_ptr + row_off + tl.minimum(cr, W - 1), mask=mr, other=0) != 0) & mr
            zr_k = tl.load(Z_ptr + row_off + tl.minimum(cr, W - 1), mask=vr, other=1e9)
            zmin = tl.minimum(zmin, tl.where(vr, zr_k, 1e9))
        dz = tl.abs(zl - zr)
        both_n = has_l & has_r
        crack = is_hole & both_n & (dz < SAME_T) & ((right_idx - left_idx) <= CRACK_SPAN)
        dgap = z_lo - zmin
        gapz = is_hole & both_n & (~crack) & (dgap > GAP_MIN) & (dz < GAP_RATIO * dgap)
        zref = tl.where(gapz, zmin, z_lo)
        zref = tl.where(zref > 1e8, 0.0, zref)
        return li, ri, has_l, has_r, zl, zr, zref, crack

    @triton.jit
    def _thin_zref_kernel(
        Z_ptr,
        VALID_ptr,
        ZREF_ptr,
        H,
        W,
        CRACK_SPAN,
        SAME_T,
        GAP_MIN,
        GAP_RATIO,
        BLOCK_W: tl.constexpr,
    ):
        """Background reference depth of non-crack holes (1e9 elsewhere) -> input of the fringe erosion."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W
        valid = (tl.load(VALID_ptr + row_off + cols, mask=in_b, other=1) != 0) & in_b
        is_hole = (~valid) & in_b
        if tl.sum(is_hole.to(tl.int32), axis=0) == 0:
            tl.store(ZREF_ptr + row_off + cols, tl.full([BLOCK_W], 1e9, dtype=tl.float32), mask=in_b)
            return
        li, ri, has_l, has_r, zl, zr, zref, crack = _thin_scan_core(
            Z_ptr, VALID_ptr, row_off, cols, valid, is_hole, W, CRACK_SPAN, SAME_T, GAP_MIN, GAP_RATIO
        )
        tl.store(ZREF_ptr + row_off + cols, tl.where(is_hole & (~crack), zref, 1e9), mask=in_b)

    @triton.jit
    def _thin_acc(VALID_ptr, Z_ptr, row_off, p, W, zref, TOL_NEAR, TOL_FAR, m):
        """Pixel p is valid background at the hole's depth."""
        ok = m & (p >= 0) & (p < W)
        pc = tl.minimum(tl.maximum(p, 0), W - 1)
        v = (tl.load(VALID_ptr + row_off + pc, mask=ok, other=0) != 0) & ok
        z = tl.load(Z_ptr + row_off + pc, mask=v, other=1e9)
        return v & (z <= zref + TOL_NEAR) & (z >= zref - TOL_FAR)

    @triton.jit
    def _thin_walk(VALID_ptr, Z_ptr, row_off, start, step, d, W, zref, TOL_NEAR, TOL_FAR, active,
                   MAXWALK: tl.constexpr):
        """d-th clean background pixel walking from `start` in direction `step` (+1 / -1).

        Clean = background at the hole's depth with both walk-neighbours background too, so thin
        foreground objects and their 1 px fringe are skipped instead of mirrored.
        Returns (src, found, n_clean_seen, first_clean_dist).
        """
        pos = start + step
        a0 = _thin_acc(VALID_ptr, Z_ptr, row_off, start, W, zref, TOL_NEAR, TOL_FAR, active)
        a1 = _thin_acc(VALID_ptr, Z_ptr, row_off, pos, W, zref, TOL_NEAR, TOL_FAR, active)
        a2 = _thin_acc(VALID_ptr, Z_ptr, row_off, pos + step, W, zref, TOL_NEAR, TOL_FAR, active)
        cnt = tl.zeros_like(d)
        src = start
        first = tl.full(d.shape, 1 << 20, dtype=tl.int32)
        found = active & (d <= 0)
        run = active & (~found)
        k = 1
        while (tl.sum(run.to(tl.int32), axis=0) > 0) & (k <= MAXWALK):
            g = run & a0 & a1 & a2
            cnt += g.to(tl.int32)
            first = tl.where(g & (first > k), k, first)
            hit = g & (cnt == d)
            src = tl.where(hit, pos, src)
            found = found | hit
            run = run & (~hit) & (pos > 0) & (pos < W - 1)
            pos += step
            a0 = a1
            a1 = a2
            a2 = _thin_acc(VALID_ptr, Z_ptr, row_off, pos + step, W, zref, TOL_NEAR, TOL_FAR, run)
            k += 1
        return src, found, cnt, first

    @triton.jit
    def _thin_fill_kernel(
        RGB_ptr,
        RGB2_ptr,
        Z_ptr,
        VALID_ptr,
        HOLE_ptr,
        EFFZ_ptr,
        H,
        W,
        CRACK_SPAN,
        SAME_T,
        GAP_MIN,
        GAP_RATIO,
        TOL_NEAR,
        TOL_FAR,
        MAXWALK: tl.constexpr,
        DUAL: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Scan + background-only mirror fill, in place (and into RGB2 when DUAL) + HOLE/EFFZ for smoothing.

        Fast path = the original mirror pixel when it and both neighbours are background at the hole's
        depth. Otherwise (pole, fringe, other hole or other surface at the mirror spot, or a fg<->fg gap)
        walk outward counting only clean background pixels; narrow runs ping-pong inside the run; holes
        with background on both sides cross-fade two mirrors; same-surface cracks interpolate.
        """
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        b = pid_row // H
        y = pid_row % H
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W
        hw = H * W
        valid = (tl.load(VALID_ptr + row_off + cols, mask=in_b, other=1) != 0) & in_b
        is_hole = (~valid) & in_b
        zv = tl.load(Z_ptr + row_off + cols, mask=in_b, other=0.0)
        if tl.sum(is_hole.to(tl.int32), axis=0) == 0:
            tl.store(HOLE_ptr + row_off + cols, tl.zeros([BLOCK_W], dtype=tl.uint8), mask=in_b)
            tl.store(EFFZ_ptr + row_off + cols, zv, mask=in_b)
            return

        li, ri, has_l, has_r, zl, zr, zref, crack = _thin_scan_core(
            Z_ptr, VALID_ptr, row_off, cols, valid, is_hole, W, CRACK_SPAN, SAME_T, GAP_MIN, GAP_RATIO
        )
        big = is_hole & (~crack)
        good_l = big & has_l & (zl <= zref + TOL_NEAR) & (zl >= zref - TOL_FAR)
        good_r = big & has_r & (zr <= zref + TOL_NEAR) & (zr >= zref - TOL_FAR)
        gap = big & (~good_l) & (~good_r)
        d_l = cols - li
        d_r = ri - cols
        s_l = li - d_l
        s_r = ri + d_r
        fast_l = good_l & _thin_acc(VALID_ptr, Z_ptr, row_off, s_l, W, zref, TOL_NEAR, TOL_FAR, good_l)
        fast_l = fast_l & _thin_acc(VALID_ptr, Z_ptr, row_off, s_l - 1, W, zref, TOL_NEAR, TOL_FAR, fast_l)
        fast_l = fast_l & _thin_acc(VALID_ptr, Z_ptr, row_off, s_l + 1, W, zref, TOL_NEAR, TOL_FAR, fast_l)
        fast_r = good_r & _thin_acc(VALID_ptr, Z_ptr, row_off, s_r, W, zref, TOL_NEAR, TOL_FAR, good_r)
        fast_r = fast_r & _thin_acc(VALID_ptr, Z_ptr, row_off, s_r - 1, W, zref, TOL_NEAR, TOL_FAR, fast_r)
        fast_r = fast_r & _thin_acc(VALID_ptr, Z_ptr, row_off, s_r + 1, W, zref, TOL_NEAR, TOL_FAR, fast_r)
        walk_l = ((good_l & (~fast_l)) | gap) & has_l
        walk_r = ((good_r & (~fast_r)) | gap) & has_r
        src_l, f_l, n_l, first_l = _thin_walk(
            VALID_ptr, Z_ptr, row_off, li, -1, d_l, W, zref, TOL_NEAR, TOL_FAR, walk_l, MAXWALK
        )
        src_r, f_r, n_r, first_r = _thin_walk(
            VALID_ptr, Z_ptr, row_off, ri, 1, d_r, W, zref, TOL_NEAR, TOL_FAR, walk_r, MAXWALK
        )
        src_l = tl.where(fast_l, s_l, src_l)
        f_l = f_l | fast_l
        src_r = tl.where(fast_r, s_r, src_r)
        f_r = f_r | fast_r

        # Narrow background run: ping-pong mirror inside the run instead of stretching one pixel.
        need_pl = walk_l & (~f_l) & (n_l > 0)
        nl2 = tl.maximum(n_l, 1)
        m_l = (tl.maximum(d_l, 1) - 1) % (2 * nl2)
        dpp_l = tl.where(m_l < nl2, m_l + 1, 2 * nl2 - m_l)
        src_l2, f_l2, _nl, _fl = _thin_walk(
            VALID_ptr, Z_ptr, row_off, li, -1, dpp_l, W, zref, TOL_NEAR, TOL_FAR, need_pl, MAXWALK
        )
        src_l = tl.where(need_pl & f_l2, src_l2, src_l)
        f_l = f_l | (need_pl & f_l2)
        need_pr = walk_r & (~f_r) & (n_r > 0)
        nr2 = tl.maximum(n_r, 1)
        m_r = (tl.maximum(d_r, 1) - 1) % (2 * nr2)
        dpp_r = tl.where(m_r < nr2, m_r + 1, 2 * nr2 - m_r)
        src_r2, f_r2, _nr, _fr = _thin_walk(
            VALID_ptr, Z_ptr, row_off, ri, 1, dpp_r, W, zref, TOL_NEAR, TOL_FAR, need_pr, MAXWALK
        )
        src_r = tl.where(need_pr & f_r2, src_r2, src_r)
        f_r = f_r | (need_pr & f_r2)

        both = good_l & good_r & f_l & f_r
        use_l = (~both) & f_l & (good_l | ((~good_r) & ((~f_r) | (first_l <= first_r))))
        use_r = (~both) & (~use_l) & f_r
        none = big & (~both) & (~use_l) & (~use_r)
        edge = tl.where(zl <= zr, li, ri)  # last resort: old nearest lower-depth side
        t = tl.minimum(tl.maximum((cols - li).to(tl.float32) / tl.maximum(ri - li, 1).to(tl.float32), 0.0), 1.0)
        src_l = tl.minimum(tl.maximum(src_l, 0), W - 1)
        src_r = tl.minimum(tl.maximum(src_r, 0), W - 1)
        for ch in range(0, 3):
            c_off = (b * 3 + ch) * hw + y * W
            cl = tl.load(RGB_ptr + c_off + src_l, mask=both | use_l, other=0.0)
            cr = tl.load(RGB_ptr + c_off + src_r, mask=both | use_r, other=0.0)
            ce = tl.load(RGB_ptr + c_off + edge, mask=none, other=0.0)
            ll = tl.load(RGB_ptr + c_off + li, mask=crack, other=0.0)
            rr = tl.load(RGB_ptr + c_off + ri, mask=crack, other=0.0)
            val = tl.where(
                both,
                cl * (1.0 - t) + cr * t,
                tl.where(use_l, cl, tl.where(use_r, cr, tl.where(none, ce, ll * (1.0 - t) + rr * t))),
            )
            tl.store(RGB_ptr + c_off + cols, val, mask=is_hole)
            if DUAL:
                tl.store(RGB2_ptr + c_off + cols, val, mask=is_hole)
        effz = tl.where(big, zref, tl.where(crack, 0.5 * (zl + zr), zv))
        tl.store(HOLE_ptr + row_off + cols, is_hole.to(tl.uint8), mask=in_b)
        tl.store(EFFZ_ptr + row_off + cols, effz, mask=in_b)

    @triton.jit
    def _thin_smooth_sparse_kernel(
        IN_RGB_ptr,
        OUT_RGB_ptr,
        HOLE_ptr,
        EFFZ_ptr,
        H,
        W,
        BLOCK_W: tl.constexpr,
    ):
        """Same depth-gated 3x3 pass as _smooth_holes_pass_kernel, writing hole pixels only (OUT already
        holds every non-hole pixel), so hole-free tiles cost nothing."""
        pid_x = tl.program_id(0)
        pid_row = tl.program_id(1)
        b = pid_row // H
        y = pid_row % H
        cols = pid_x * BLOCK_W + tl.arange(0, BLOCK_W)
        in_b = cols < W
        row_off = pid_row * W
        is_hole = (tl.load(HOLE_ptr + row_off + cols, mask=in_b, other=0) != 0) & in_b
        if tl.sum(is_hole.to(tl.int32), axis=0) == 0:
            return
        hw = H * W
        my_z = tl.load(EFFZ_ptr + row_off + cols, mask=in_b, other=0.0)
        acc_r = tl.zeros([BLOCK_W], dtype=tl.float32)
        acc_g = tl.zeros([BLOCK_W], dtype=tl.float32)
        acc_b = tl.zeros([BLOCK_W], dtype=tl.float32)
        w_sum = tl.zeros([BLOCK_W], dtype=tl.float32)
        for dy in range(-1, 2):
            ny = y + dy
            valid_y = (ny >= 0) & (ny < H)
            ny_c = tl.minimum(tl.maximum(ny, 0), H - 1)
            wy = tl.where(dy == 0, 2.0, 1.0)
            for dx in range(-1, 2):
                nx = cols + dx
                valid_xy = valid_y & (nx >= 0) & (nx < W) & is_hole
                nx_c = tl.minimum(tl.maximum(nx, 0), W - 1)
                wx = tl.where(dx == 0, 2.0, 1.0)
                n_row = (b * H + ny_c) * W
                n_hole = tl.load(HOLE_ptr + n_row + nx_c, mask=valid_xy, other=0) != 0
                n_z = tl.load(EFFZ_ptr + n_row + nx_c, mask=valid_xy, other=1e9)
                allow = valid_xy & (n_hole | (n_z <= my_z + 0.06))
                w_eff = tl.where(allow, wx * wy, 0.0)
                w_sum += w_eff
                acc_r += w_eff * tl.load(IN_RGB_ptr + (b * 3 + 0) * hw + ny_c * W + nx_c, mask=allow, other=0.0)
                acc_g += w_eff * tl.load(IN_RGB_ptr + (b * 3 + 1) * hw + ny_c * W + nx_c, mask=allow, other=0.0)
                acc_b += w_eff * tl.load(IN_RGB_ptr + (b * 3 + 2) * hw + ny_c * W + nx_c, mask=allow, other=0.0)
        inv_w = 1.0 / tl.maximum(w_sum, 1e-4)
        base = y * W + cols
        tl.store(OUT_RGB_ptr + (b * 3 + 0) * hw + base, tl.minimum(tl.maximum(acc_r * inv_w, 0.0), 1.0), mask=is_hole)
        tl.store(OUT_RGB_ptr + (b * 3 + 1) * hw + base, tl.minimum(tl.maximum(acc_g * inv_w, 0.0), 1.0), mask=is_hole)
        tl.store(OUT_RGB_ptr + (b * 3 + 2) * hw + base, tl.minimum(tl.maximum(acc_b * inv_w, 0.0), 1.0), mask=is_hole)


def _smooth_holes_triton(
    rgb_b: torch.Tensor,
    hole_u8: torch.Tensor,
    eff_z: torch.Tensor,
    passes: int = 3,
) -> torch.Tensor:
    b, _, h, w = rgb_b.shape
    src = rgb_b.contiguous()
    if passes <= 0:
        return src.clamp(0.0, 1.0)
    dst = torch.empty_like(src)
    grid = (triton.cdiv(w, 256), b * h)
    for _ in range(int(passes)):
        _smooth_holes_pass_kernel[grid](src, dst, hole_u8, eff_z, h, w, BLOCK_W=256, num_warps=4)
        src, dst = dst, src
    return src


def _forward_splat_1d_triton(
    rgb_in: torch.Tensor,
    shifts_b: torch.Tensor,
    z_b: torch.Tensor,
    z_beta: float = 60.0,
    cliff_threshold: float = 2.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton 1D subpixel Z-buffered forward splat (bit-exact match, ~5-6x faster)."""
    b, h, w = shifts_b.shape
    rgb_shared = rgb_in.ndim == 3
    rgb_c = rgb_in.contiguous()
    sh_c = shifts_b.contiguous()
    z_c = z_b.contiguous()
    dev = shifts_b.device

    zmax_i32 = torch.full((b, h, w), -1, device=dev, dtype=torch.int32)
    den = torch.zeros((b, h, w), device=dev, dtype=torch.float32)
    znum = torch.zeros((b, h, w), device=dev, dtype=torch.float32)
    rnum = torch.zeros((b, h, w), device=dev, dtype=torch.float32)
    gnum = torch.zeros((b, h, w), device=dev, dtype=torch.float32)
    bnum = torch.zeros((b, h, w), device=dev, dtype=torch.float32)

    out_rgb = torch.empty((b, 3, h, w), device=dev, dtype=torch.float32)
    out_z = torch.empty((b, h, w), device=dev, dtype=torch.float32)
    out_valid = torch.empty((b, h, w), device=dev, dtype=torch.uint8)

    grid = (triton.cdiv(w, 256), b * h)
    _splat_pass1_zmax_kernel[grid](sh_c, z_c, zmax_i32, h, w, float(cliff_threshold), BLOCK_W=256, num_warps=4)
    _splat_pass2_accum_kernel[grid](
        rgb_c,
        sh_c,
        z_c,
        zmax_i32,
        den,
        znum,
        rnum,
        gnum,
        bnum,
        h,
        w,
        float(z_beta),
        float(cliff_threshold),
        RGB_SHARED=rgb_shared,
        BLOCK_W=256,
        num_warps=4,
    )
    _splat_pass3_norm_sliver_kernel[grid](
        den, znum, rnum, gnum, bnum, out_rgb, out_z, out_valid, h, w, BLOCK_W=256, num_warps=4
    )
    return out_rgb, out_z, out_valid != 0


def _forward_splat_1d_triton_thin(
    rgb_in: torch.Tensor,
    shifts_b: torch.Tensor,
    z_b: torch.Tensor,
    z_beta: float = 60.0,
    cliff_threshold: float = 2.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton splat with the fold-over edge-pixel test (THIN_OBJECT_FILL).

    Returns ``(rgb_pair (2, b, 3, h, w), warped_z (b, h, w), valid_u8 (b, h, w))``; both RGB buffers hold
    the same warped image so the fill can smooth by ping-pong without copying the whole frame.
    """
    b, h, w = shifts_b.shape
    rgb_shared = rgb_in.ndim == 3
    rgb_c = rgb_in.contiguous()
    sh_c = shifts_b.contiguous()
    z_c = z_b.contiguous()
    dev = shifts_b.device

    zmax_i32 = torch.full((b, h, w), -1, device=dev, dtype=torch.int32)
    acc = torch.zeros((5, b, h, w), device=dev, dtype=torch.float32)
    keep_u8 = torch.empty((b, h, w), device=dev, dtype=torch.uint8)
    out_rgb = torch.empty((2, b, 3, h, w), device=dev, dtype=torch.float32)
    out_z = torch.empty((b, h, w), device=dev, dtype=torch.float32)
    out_valid = torch.empty((b, h, w), device=dev, dtype=torch.uint8)

    grid = (triton.cdiv(w, 256), b * h)
    _thin_splat_pass1_kernel[grid](
        sh_c, z_c, zmax_i32, keep_u8, h, w, float(cliff_threshold), float(_THIN_RAMP_EPS), BLOCK_W=256, num_warps=4
    )
    _thin_splat_pass2_kernel[grid](
        rgb_c,
        sh_c,
        z_c,
        zmax_i32,
        keep_u8,
        acc[0],
        acc[1],
        acc[2],
        acc[3],
        acc[4],
        h,
        w,
        float(z_beta),
        RGB_SHARED=rgb_shared,
        BLOCK_W=256,
        num_warps=4,
    )
    _thin_splat_pass3_dual_kernel[grid](
        acc[0], acc[1], acc[2], acc[3], acc[4], out_rgb[0], out_rgb[1], out_z, out_valid, h, w, BLOCK_W=256, num_warps=4
    )
    return out_rgb, out_z, out_valid


def _fill_disocclusions_triton_thin(
    rgb_pair: torch.Tensor,
    warped_z_b: torch.Tensor,
    valid_u8: torch.Tensor,
    smooth_passes: int = 3,
) -> torch.Tensor:
    """Thin-object-safe background mirror fill (THIN_OBJECT_FILL) for the output of
    ``_forward_splat_1d_triton_thin``. Returns the filled ``(b, 3, h, w)`` buffer (one of ``rgb_pair``)."""
    _, b, _, h, w = rgb_pair.shape
    dev = rgb_pair.device
    rgb = rgb_pair[0]
    z = warped_z_b
    v8 = valid_u8
    scan_args = (float(_THIN_CRACK_SPAN), float(_THIN_SAME_T), float(_THIN_GAP_MIN), float(_THIN_GAP_RATIO))
    # 32-wide single-warp programs: the scan/walk loops end per warp instead of per 128-px block.
    grid32 = (triton.cdiv(w, 32), b * h)
    grid128 = (triton.cdiv(w, 128), b * h)
    if w > 12:
        zref = torch.empty((b, h, w), device=dev, dtype=torch.float32)
        _thin_zref_kernel[grid32](z, v8, zref, h, w, *scan_args, BLOCK_W=32, num_warps=1)
        v8e = torch.empty_like(v8)
        _fill_pass2_erode_kernel[grid128](z, v8, zref, v8e, h, w, BLOCK_W=128, num_warps=4)
        v8 = v8e
    hole = torch.empty((b, h, w), device=dev, dtype=torch.uint8)
    effz = torch.empty((b, h, w), device=dev, dtype=torch.float32)
    dual = int(smooth_passes) > 0
    _thin_fill_kernel[grid32](
        rgb,
        rgb_pair[1],
        z,
        v8,
        hole,
        effz,
        h,
        w,
        *scan_args,
        float(_THIN_TOL_NEAR),
        float(_THIN_TOL_FAR),
        MAXWALK=_THIN_MAXWALK,
        DUAL=dual,
        BLOCK_W=32,
        num_warps=1,
    )
    if not dual:
        return rgb
    src, dst = rgb, rgb_pair[1]
    for _ in range(int(smooth_passes)):
        _thin_smooth_sparse_kernel[grid128](src, dst, hole, effz, h, w, BLOCK_W=128, num_warps=4)
        src, dst = dst, src
    return src


def _get_cols_f(w: int, device: torch.device) -> torch.Tensor:
    key = (str(device), w)
    t = _COLS_F_CACHE.get(key)
    if t is None:
        t = torch.arange(w, device=device, dtype=torch.float32).unsqueeze(0)
        _COLS_F_CACHE[key] = t
    return t


def _get_cols_l(w: int, device: torch.device) -> torch.Tensor:
    key = (str(device), w)
    t = _COLS_L_CACHE.get(key)
    if t is None:
        t = torch.arange(w, device=device, dtype=torch.long).unsqueeze(0)
        _COLS_L_CACHE[key] = t
    return t


def _get_gauss_kernels(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    pair = _GAUSS_CACHE.get(key)
    if pair is None:
        k = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            device=device,
            dtype=torch.float32,
        )
        k = (k / k.sum()).view(1, 1, 3, 3)
        k3 = k.expand(3, 1, 3, 3).contiguous()
        pair = (k, k3)
        _GAUSS_CACHE[key] = pair
    return pair


def _upsample_inv_depth(inv_depth: torch.Tensor, rgb: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Resize ``(Hl, Wl)`` inverse depth to ``(h, w)``.

    Upsampling on CUDA + Triton uses the edge-aware RGB-guided kernel (``rgb`` must be the
    ``(3, h, w)`` frame being warped); every other case keeps the original bilinear resize.
    """
    hl, wl = int(inv_depth.shape[-2]), int(inv_depth.shape[-1])
    if (
        EDGE_AWARE_DEPTH_UPSAMPLE
        and _HAS_TRITON
        and inv_depth.ndim == 2
        and inv_depth.is_cuda
        and rgb.is_cuda
        and tuple(rgb.shape) == (3, h, w)
        and h > hl
        and w > wl
    ):
        inv_lo = torch.nan_to_num(inv_depth.float(), nan=0.0, posinf=1e3, neginf=0.0).clamp_(min=0.0).contiguous()
        rgb_c = rgb.float().contiguous()
        guide_lo = F.interpolate(rgb_c.unsqueeze(0), size=(hl, wl), mode="bilinear", align_corners=False)[0].contiguous()
        out = torch.empty((h, w), device=rgb_c.device, dtype=torch.float32)
        grid = (triton.cdiv(w, 128), h)
        _jbu_depth_upsample_kernel[grid](
            inv_lo,
            guide_lo,
            rgb_c,
            out,
            h,
            w,
            hl,
            wl,
            float(wl) / float(w),
            float(hl) / float(h),
            1.0 / (2.0 * _JBU_SIGMA_R * _JBU_SIGMA_R),
            1.0 / (2.0 * _JBU_SIGMA_S * _JBU_SIGMA_S),
            float(_JBU_EDGE_T),
            BLOCK_W=128,
            num_warps=4,
        )
        return out
    return F.interpolate(
        inv_depth.float().unsqueeze(0).unsqueeze(0),
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )[0, 0]

SBSFormat = Literal[
    "full_sbs",
    "half_sbs",
    "cross_eye_sbs",
    "anaglyph",
    "top_bottom",
]
DepthMode = Literal["adaptive", "metric"]
FillMethod = Literal["mirror", "stretch", "telea"]
EdgeMode = Literal["crop", "pad"]
WarpMode = Literal["symmetric", "left_fixed"]


@dataclass
class StereoConfig:
    """Parameters controlling stereoscopic 3D synthesis."""

    sbs_format: SBSFormat = "full_sbs"
    depth_mode: DepthMode = "adaptive"
    # Adaptive mode: max disparity across the scene depth range as % of image width.
    # 1.7% of 1920 px = ~33 px total disparity (±16 px per eye in symmetric mode).
    stereo_strength_pct: float = 1.7
    # Metric mode: virtual interpupillary distance (baseline) in millimeters.
    ipd_mm: float = 65.0
    # Convergence / pop-out in [0.0, 1.0]:
    #   0.0 = convergence at nearest object (entire scene behind screen, comfortable window)
    #   0.35 = balanced cinema (subtle foreground pop-out, deep background)
    #   1.0 = convergence at far background (maximum pop-out in front of screen)
    pop_out: float = 0.35
    # Non-linear depth curve (1.0 = linear inverse depth; <1.0 boosts mid/background separation)
    depth_gamma: float = 0.5
    # Safety cap on per-pixel disparity (% of width) to prevent painful double vision
    max_disparity_pct: float = 4.5
    # Symmetric shifts both eyes ±half disparity (smaller holes); left_fixed keeps left eye original
    warp_mode: WarpMode = "symmetric"
    # Disocclusion hole-filling method
    fill_method: FillMethod = "mirror"
    # Frame border handling after horizontal shift
    edge_mode: EdgeMode = "crop"
    # Softmax Z-buffer sharpness (higher = sharper occlusion boundary)
    z_beta: float = 60.0
    # Flying-pixel depth cliff threshold (px/px horizontal stretch on both sides)
    cliff_threshold: float = 1.6
    # Temporal EMA smoothing factor for adaptive near/far range (0 = locked to first frame)
    range_ema_alpha: float = 0.04


class TemporalDepthNormalizer:
    """Tracks temporally smooth inverse-depth near/far bounds across a video."""

    def __init__(self, ema_alpha: float = 0.04):
        self.ema_alpha = ema_alpha
        self.inv_d_far: float | None = None
        self.inv_d_near: float | None = None
        self.locked_edge_margin: int | None = None
        self._locked_margin_key: tuple[int, float, float] | None = None

    def reset(self) -> None:
        self.inv_d_far = None
        self.inv_d_near = None
        self.locked_edge_margin = None
        self._locked_margin_key = None

    def update(self, inv_depth: torch.Tensor) -> tuple[float, float]:
        """Update and return smoothed (inv_d_far, inv_d_near) quantiles."""
        # Subsample for ultra-fast quantile calculation on GPU
        h, w = inv_depth.shape
        stride = max(1, min(h, w) // 180)
        sample = inv_depth[::stride, ::stride].reshape(-1)
        finite = sample[torch.isfinite(sample) & (sample >= 0)]
        if finite.numel() < 16:
            return (0.0, 1.0)

        q = torch.quantile(
            finite.float(),
            torch.tensor([0.02, 0.98], device=finite.device, dtype=torch.float32),
        )
        cur_far = float(q[0].item())
        cur_near = float(q[1].item())

        # Ensure non-degenerate depth span
        if cur_near - cur_far < 1e-5:
            cur_near = cur_far + 1e-3

        if self.inv_d_far is None or self.inv_d_near is None:
            self.inv_d_far = cur_far
            self.inv_d_near = cur_near
        elif self.ema_alpha > 0.0:
            a = self.ema_alpha
            self.inv_d_far = (1.0 - a) * self.inv_d_far + a * cur_far
            self.inv_d_near = (1.0 - a) * self.inv_d_near + a * cur_near

        return self.inv_d_far, self.inv_d_near


def compute_disparity_and_priority(
    inv_depth: torch.Tensor,
    config: StereoConfig,
    normalizer: TemporalDepthNormalizer | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute signed total disparity in pixels and normalized z-priority in [0, ~1.3].

    Depth Pro 2 defines ``inverse_depth = f_px / (W * Z)``:
      - Larger ``inverse_depth`` = closer to camera
      - ``inverse_depth == 0`` = infinitely far (sky)

    Returns:
        total_disp_px: ``(H, W)`` float32 signed horizontal total disparity (Left - Right).
            Positive values are in front of the screen plane (crossed / pop-out);
            negative values are behind the screen plane (uncrossed / deep window).
        z_priority: ``(H, W)`` float32 normalized inverse depth for Z-buffering (higher = nearer).
    """
    h, w = inv_depth.shape
    inv_d = torch.nan_to_num(inv_depth.float(), nan=0.0, posinf=1e3, neginf=0.0).clamp(min=0.0)

    if normalizer is None:
        normalizer = TemporalDepthNormalizer(ema_alpha=0.0)
    inv_far, inv_near = normalizer.update(inv_d)
    span = max(inv_near - inv_far, 1e-5)

    # Normalized depth in [0, 1.35] for Z-buffer priority and adaptive disparity
    d_norm = ((inv_d - inv_far) / span).clamp(0.0, 1.35)
    z_priority = d_norm

    pop_out = float(np.clip(config.pop_out, 0.0, 1.0))
    max_cap_px = (config.max_disparity_pct / 100.0) * w

    if config.depth_mode == "metric":
        # Physically exact stereo disparity: d = f_px * B / Z = W * B_meters * inverse_depth
        baseline_m = max(0.0, config.ipd_mm) / 1000.0
        inv_zero = (1.0 - pop_out) * inv_near + pop_out * inv_far
        total_disp = w * baseline_m * (inv_d - inv_zero)
        if abs(config.depth_gamma - 1.0) > 1e-3:
            sign = torch.sign(total_disp)
            mag = (total_disp.abs() / max(max_cap_px, 1.0)).clamp(0.0, 2.0)
            total_disp = sign * (mag.pow(config.depth_gamma) * max(max_cap_px, 1.0))
    else:
        # Adaptive normalized disparity: consistent, comfortable 3D across all scenes
        if abs(config.depth_gamma - 1.0) > 1e-3:
            d_curved = d_norm.pow(config.depth_gamma)
        else:
            d_curved = d_norm
        zero_level = 1.0 - pop_out
        base_disp_px = (config.stereo_strength_pct / 100.0) * w
        total_disp = (d_curved - zero_level) * base_disp_px

    total_disp = total_disp.clamp(-max_cap_px, max_cap_px)
    return total_disp, z_priority


def _forward_splat_1d(
    rgb: torch.Tensor,
    shift_px: torch.Tensor,
    z_priority: torch.Tensor,
    z_beta: float = 60.0,
    cliff_threshold: float = 2.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Subpixel Z-buffered 1D horizontal forward splatting on GPU/CPU.

    Args:
        rgb: ``(3, H, W)`` float32 in [0, 1].
        shift_px: ``(H, W)`` float32 horizontal shift (+ shifts right, - shifts left).
        z_priority: ``(H, W)`` float32 inverse depth priority (higher = closer = wins overlap).
        z_beta: Softmax sharpness controlling foreground dominance over background.
        cliff_threshold: Horizontal stretch threshold on BOTH sides to suppress flying edge pixels.

    Returns:
        warped_rgb: ``(3, H, W)`` float32 (zeros in disocclusion holes).
        warped_z: ``(H, W)`` float32 (``-1e9`` in disocclusion holes).
        valid: ``(H, W)`` bool mask of filled pixels.
    """
    _, h, w = rgb.shape
    device = rgb.device

    cols = _get_cols_f(w, device).expand(h, w)
    x_dst = cols + shift_px

    # Suppress mixed transition ("flying") pixels sitting on stretching depth cliffs.
    # A clean foreground or background boundary pixel stretches only on ONE side;
    # a floating mixed pixel stretches strongly on BOTH sides.
    if cliff_threshold > 0.0 and w > 2:
        dx = x_dst[:, 1:] - x_dst[:, :-1]
        step_r = F.pad(dx, (0, 1), value=1.0)
        step_l = F.pad(dx, (1, 0), value=1.0)
        is_flying = (step_l > cliff_threshold) & (step_r > cliff_threshold)
    else:
        is_flying = torch.zeros((h, w), device=device, dtype=torch.bool)

    x0 = torch.floor(x_dst).long()
    x1 = x0 + 1
    w1 = (x_dst - x0.float()).clamp(0.0, 1.0)
    w0 = 1.0 - w1

    keep = ~is_flying
    m0 = keep & (x0 >= 0) & (x0 < w)
    m1 = keep & (x1 >= 0) & (x1 < w)

    idx0 = x0.clamp(0, w - 1)
    idx1 = x1.clamp(0, w - 1)

    # Pass 1: exact Z-max buffer per destination pixel for numerically stable softmax
    neg_inf = torch.full((h, w), -1e9, device=device, dtype=torch.float32)
    z_src0 = torch.where(m0, z_priority, neg_inf)
    z_src1 = torch.where(m1, z_priority, neg_inf)

    z_max = neg_inf.clone()
    z_max.scatter_reduce_(1, idx0, z_src0, reduce="amax", include_self=True)
    z_max.scatter_reduce_(1, idx1, z_src1, reduce="amax", include_self=True)

    # Pass 2: depth-priority weighted subpixel splatting
    dz0 = (z_priority - z_max.gather(1, idx0)).clamp(max=0.0)
    dz1 = (z_priority - z_max.gather(1, idx1)).clamp(max=0.0)

    zeros = torch.zeros((h, w), device=device, dtype=torch.float32)
    wt0 = torch.where(m0, w0 * torch.exp(z_beta * dz0), zeros)
    wt1 = torch.where(m1, w1 * torch.exp(z_beta * dz1), zeros)

    den = torch.zeros((h, w), device=device, dtype=torch.float32)
    den.scatter_add_(1, idx0, wt0)
    den.scatter_add_(1, idx1, wt1)

    z_num = torch.zeros((h, w), device=device, dtype=torch.float32)
    z_num.scatter_add_(1, idx0, wt0 * z_priority)
    z_num.scatter_add_(1, idx1, wt1 * z_priority)

    rgb_num = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    idx0_3 = idx0.unsqueeze(0).expand(3, -1, -1)
    idx1_3 = idx1.unsqueeze(0).expand(3, -1, -1)
    rgb_num.scatter_add_(2, idx0_3, rgb * wt0.unsqueeze(0))
    rgb_num.scatter_add_(2, idx1_3, rgb * wt1.unsqueeze(0))

    valid = den > 1e-4

    # Remove isolated 1-3px floating transition slivers trapped inside disocclusion holes:
    # A real object edge only borders a hole on ONE side; only floating edge pixels have
    # holes on BOTH their left and right within a few pixels.
    if w > 8:
        hole_f = (~valid).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        # Check if there is a hole anywhere in [x-3, x-1] AND anywhere in [x+1, x+3]
        left_hole = F.max_pool2d(F.pad(hole_f[:, :, :, :-1], (3, 0, 0, 0)), kernel_size=(1, 3), stride=1) > 0.5
        right_hole = F.max_pool2d(F.pad(hole_f[:, :, :, 1:], (0, 3, 0, 0)), kernel_size=(1, 3), stride=1) > 0.5
        floating_sliver = valid & left_hole[0, 0] & right_hole[0, 0]
        valid = valid & (~floating_sliver)

    safe_den = den.clamp(min=1e-4)
    warped_rgb = torch.where(valid.unsqueeze(0), rgb_num / safe_den.unsqueeze(0), torch.zeros_like(rgb_num))
    warped_z = torch.where(valid, z_num / safe_den, neg_inf)
    return warped_rgb, warped_z, valid


def _fill_disocclusions_gpu(
    warped_rgb: torch.Tensor,
    warped_z: torch.Tensor,
    valid: torch.Tensor,
    method: Literal["mirror", "stretch"] = "mirror",
    smooth_passes: int = 3,
) -> torch.Tensor:
    """Fill disocclusion holes strictly from the background (farther) side on GPU.

    Uses O(1) prefix-scan (cummax/cummin) to locate exact left/right valid boundary pixels,
    selects the lower-inverse-depth (background) side to prevent foreground color halos,
    optionally reflects background texture (depth-guarded), and applies depth-gated
    normalized smoothing strictly inside holes.
    """
    is_cuda = valid.is_cuda
    if (not is_cuda) and bool(valid.all()):
        return warped_rgb

    _, h, w = warped_rgb.shape
    device = warped_rgb.device
    cols = _get_cols_l(w, device).expand(h, w)

    # Nearest valid column to the LEFT of each pixel (-1 if none)
    left_cand = torch.where(valid, cols, -1)
    left_idx, _ = torch.cummax(left_cand, dim=1)

    # Nearest valid column to the RIGHT of each pixel (w if none)
    right_cand = torch.where(valid, cols, w)
    right_idx_rev, _ = torch.cummin(torch.flip(right_cand, dims=[1]), dim=1)
    right_idx = torch.flip(right_idx_rev, dims=[1])

    has_left = left_idx >= 0
    has_right = right_idx < w
    left_safe = left_idx.clamp(0, w - 1)
    right_safe = right_idx.clamp(0, w - 1)

    z_left = torch.where(has_left, warped_z.gather(1, left_safe), 1e9)
    z_right = torch.where(has_right, warped_z.gather(1, right_safe), 1e9)

    # Background has LOWER inverse depth (z_priority)
    use_left = z_left <= z_right
    z_bg = torch.where(use_left, z_left, z_right)
    z_bg = torch.where(z_bg > 1e8, 0.0, z_bg)

    # Detect thin same-surface gaps (both sides exist and have nearly identical depth)
    same_surface = has_left & has_right & ((z_left - z_right).abs() < 0.035)

    # Erode 4px into the BACKGROUND side of true occlusion holes to remove anti-aliased
    # foreground color fringes (e.g., motion blur / chroma bleed) left behind on background depth.
    # Avoid CPU-GPU sync stalls on CUDA by running the fast masked pass unconditionally.
    cliff_hole = (~valid) & (~same_surface)
    if w > 12 and (is_cuda or bool(cliff_hole.any())):
        erode_r = 4
        cliff_z = torch.where(cliff_hole, z_bg, 1e9).unsqueeze(0).unsqueeze(0)
        near_hole_bg_z = -F.max_pool2d(
            -cliff_z, kernel_size=(1, 2 * erode_r + 1), stride=1, padding=(0, erode_r)
        )[0, 0]
        near_cliff = near_hole_bg_z < 1e8
        bg_fringe = valid & near_cliff & (warped_z <= near_hole_bg_z + 0.08)
        if is_cuda or bool(bg_fringe.any()):
            valid = valid & (~bg_fringe)
            left_cand = torch.where(valid, cols, -1)
            left_idx, _ = torch.cummax(left_cand, dim=1)
            right_cand = torch.where(valid, cols, w)
            right_idx_rev, _ = torch.cummin(torch.flip(right_cand, dims=[1]), dim=1)
            right_idx = torch.flip(right_idx_rev, dims=[1])

            has_left = left_idx >= 0
            has_right = right_idx < w
            left_safe = left_idx.clamp(0, w - 1)
            right_safe = right_idx.clamp(0, w - 1)

            z_left = torch.where(has_left, warped_z.gather(1, left_safe), 1e9)
            z_right = torch.where(has_right, warped_z.gather(1, right_safe), 1e9)
            use_left = z_left <= z_right
            z_bg = torch.where(use_left, z_left, z_right)
            z_bg = torch.where(z_bg > 1e8, 0.0, z_bg)
            same_surface = has_left & has_right & ((z_left - z_right).abs() < 0.035)

    left_rgb = warped_rgb.gather(2, left_safe.unsqueeze(0).expand(3, -1, -1))
    right_rgb = warped_rgb.gather(2, right_safe.unsqueeze(0).expand(3, -1, -1))

    # Linear interpolation for tiny same-surface micro-gaps
    span = (right_idx - left_idx).clamp(min=1).float()
    t = ((cols - left_idx).float() / span).clamp(0.0, 1.0)
    interp_rgb = left_rgb * (1.0 - t.unsqueeze(0)) + right_rgb * t.unsqueeze(0)

    if method == "mirror":
        dist_l = cols - left_idx
        dist_r = right_idx - cols

        mirror_col_l = (left_idx - dist_l).clamp(0, w - 1)
        mirror_col_r = (right_idx + dist_r).clamp(0, w - 1)
        mirror_col = torch.where(use_left, mirror_col_l, mirror_col_r)
        edge_col = torch.where(use_left, left_safe, right_safe)

        mirror_valid = valid.gather(1, mirror_col)
        mirror_z = warped_z.gather(1, mirror_col)
        mirror_ok = mirror_valid & (mirror_z <= z_bg + 0.05)
        src_col = torch.where(mirror_ok, mirror_col, edge_col)
        bg_rgb = warped_rgb.gather(2, src_col.unsqueeze(0).expand(3, -1, -1))
    else:
        bg_rgb = torch.where(use_left.unsqueeze(0), left_rgb, right_rgb)

    fill_rgb = torch.where(same_surface.unsqueeze(0), interp_rgb, bg_rgb)
    out = torch.where(valid.unsqueeze(0), warped_rgb, fill_rgb)

    # Original depth-gated normalized smoothing strictly inside holes (eliminates vertical mirror stripes)
    hole = ~valid
    if smooth_passes > 0 and (is_cuda or bool(hole.any())):
        eff_z = torch.where(valid, warped_z, z_bg)
        out = _smooth_holes_inner_only(
            out.unsqueeze(0), hole.unsqueeze(0), eff_z.unsqueeze(0), passes=int(smooth_passes)
        )[0]

    return out.clamp(0.0, 1.0)


def _fill_disocclusions_telea(
    warped_rgb: torch.Tensor,
    warped_z: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Optional OpenCV Telea inpainting fallback (CPU), pre-seeded with GPU background fill."""
    if bool(valid.all()):
        return warped_rgb
    try:
        import cv2
    except ImportError:
        return _fill_disocclusions_gpu(warped_rgb, warped_z, valid, method="mirror")

    # Pre-seed with background-aware fill to avoid edge artifacts, then run Telea on the hole mask
    img_u8 = (warped_rgb.permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
    mask_u8 = (~valid).byte().cpu().numpy() * 255
    inpainted = cv2.inpaint(img_u8, mask_u8, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    out = torch.from_numpy(inpainted).to(warped_rgb.device).permute(2, 0, 1).float().div_(255.0)
    return out


def _forward_splat_1d_batched(
    rgb_b: torch.Tensor,
    shifts_b: torch.Tensor,
    z_priority_b: torch.Tensor,
    z_beta: float = 60.0,
    cliff_threshold: float = 2.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched 2-eye subpixel Z-buffered 1D horizontal forward splatting on GPU.

    Exact mathematical match to ``_forward_splat_1d`` applied to both eyes in one kernel wave.
    """
    b, _, h, w = rgb_b.shape
    device = rgb_b.device

    cols = _get_cols_f(w, device).unsqueeze(0).expand(b, h, w)
    x_dst = cols + shifts_b

    if cliff_threshold > 0.0 and w > 2:
        dx = x_dst[:, :, 1:] - x_dst[:, :, :-1]
        step_r = F.pad(dx, (0, 1), value=1.0)
        step_l = F.pad(dx, (1, 0), value=1.0)
        is_flying = (step_l > cliff_threshold) & (step_r > cliff_threshold)
    else:
        is_flying = torch.zeros((b, h, w), device=device, dtype=torch.bool)

    x0 = torch.floor(x_dst).long()
    x1 = x0 + 1
    w1 = (x_dst - x0.float()).clamp(0.0, 1.0)
    w0 = 1.0 - w1

    keep = ~is_flying
    m0 = keep & (x0 >= 0) & (x0 < w)
    m1 = keep & (x1 >= 0) & (x1 < w)

    idx0 = x0.clamp(0, w - 1)
    idx1 = x1.clamp(0, w - 1)

    neg_inf = torch.full((b, h, w), -1e9, device=device, dtype=torch.float32)
    z_src0 = torch.where(m0, z_priority_b, neg_inf)
    z_src1 = torch.where(m1, z_priority_b, neg_inf)

    z_max = neg_inf.clone()
    z_max.scatter_reduce_(2, idx0, z_src0, reduce="amax", include_self=True)
    z_max.scatter_reduce_(2, idx1, z_src1, reduce="amax", include_self=True)

    dz0 = (z_priority_b - z_max.gather(2, idx0)).clamp(max=0.0)
    dz1 = (z_priority_b - z_max.gather(2, idx1)).clamp(max=0.0)

    zeros = torch.zeros((b, h, w), device=device, dtype=torch.float32)
    wt0 = torch.where(m0, w0 * torch.exp(z_beta * dz0), zeros)
    wt1 = torch.where(m1, w1 * torch.exp(z_beta * dz1), zeros)

    den = torch.zeros((b, h, w), device=device, dtype=torch.float32)
    den.scatter_add_(2, idx0, wt0)
    den.scatter_add_(2, idx1, wt1)

    z_num = torch.zeros((b, h, w), device=device, dtype=torch.float32)
    z_num.scatter_add_(2, idx0, wt0 * z_priority_b)
    z_num.scatter_add_(2, idx1, wt1 * z_priority_b)

    rgb_num = torch.zeros((b, 3, h, w), device=device, dtype=torch.float32)
    idx0_3 = idx0.unsqueeze(1).expand(b, 3, h, w)
    idx1_3 = idx1.unsqueeze(1).expand(b, 3, h, w)
    rgb_num.scatter_add_(3, idx0_3, rgb_b * wt0.unsqueeze(1))
    rgb_num.scatter_add_(3, idx1_3, rgb_b * wt1.unsqueeze(1))

    valid = den > 1e-4
    if w > 8:
        hole_f = (~valid).float().unsqueeze(1)
        left_hole = F.max_pool2d(F.pad(hole_f[:, :, :, :-1], (3, 0, 0, 0)), kernel_size=(1, 3), stride=1) > 0.5
        right_hole = F.max_pool2d(F.pad(hole_f[:, :, :, 1:], (0, 3, 0, 0)), kernel_size=(1, 3), stride=1) > 0.5
        valid = valid & (~(valid & left_hole[:, 0] & right_hole[:, 0]))

    safe_den = den.clamp(min=1e-4)
    warped_rgb = torch.where(valid.unsqueeze(1), rgb_num / safe_den.unsqueeze(1), torch.zeros_like(rgb_num))
    warped_z = torch.where(valid, z_num / safe_den, neg_inf)
    return warped_rgb, warped_z, valid


def _fill_disocclusions_triton(
    warped_rgb_b: torch.Tensor,
    warped_z_b: torch.Tensor,
    valid_b: torch.Tensor,
    method: Literal["mirror", "stretch"] = "mirror",
    smooth_passes: int = 3,
) -> torch.Tensor:
    """Bit-exact Triton batched horizontal disocclusion hole-fill + fused Triton hole smoothing."""
    b, _, h, w = warped_rgb_b.shape
    device = warped_rgb_b.device

    warped_rgb_c = warped_rgb_b.contiguous()
    warped_z_c = warped_z_b.contiguous()
    valid_u8 = valid_b.to(torch.uint8).contiguous()
    cliff_z = torch.empty((b, h, w), device=device, dtype=torch.float32)
    valid_eroded = torch.empty((b, h, w), device=device, dtype=torch.uint8)
    out_rgb = torch.empty_like(warped_rgb_c)
    eff_z = torch.empty((b, h, w), device=device, dtype=torch.float32)
    hole_u8 = torch.empty((b, h, w), device=device, dtype=torch.uint8)

    bw = 128
    grid = (triton.cdiv(w, bw), b * h)
    if w > 12:
        _fill_pass1_cliff_kernel[grid](warped_z_c, valid_u8, cliff_z, h, w, BLOCK_W=bw, num_warps=4)
        _fill_pass2_erode_kernel[grid](
            warped_z_c, valid_u8, cliff_z, valid_eroded, h, w, BLOCK_W=bw, num_warps=4
        )
        valid_for_fill = valid_eroded
    else:
        valid_for_fill = valid_u8

    _fill_pass3_reconstruct_kernel[grid](
        warped_rgb_c,
        warped_z_c,
        valid_for_fill,
        out_rgb,
        eff_z,
        hole_u8,
        h,
        w,
        USE_MIRROR=(method == "mirror"),
        BLOCK_W=bw,
        num_warps=4,
    )

    return _smooth_holes_triton(out_rgb, hole_u8, eff_z, passes=smooth_passes)


def warp_eye(
    rgb: torch.Tensor,
    shift_px: torch.Tensor,
    z_priority: torch.Tensor,
    config: StereoConfig,
    fast_live: bool = False,
) -> torch.Tensor:
    """Warp a single eye view from center RGB + shift map + z-priority."""
    if _HAS_TRITON and rgb.is_cuda:
        use_telea = config.fill_method == "telea" and not fast_live
        if THIN_OBJECT_FILL and not use_telea and config.fill_method != "stretch":
            rgb_pair, warped_z_b, valid_u8 = _forward_splat_1d_triton_thin(
                rgb,
                shift_px.unsqueeze(0),
                z_priority.unsqueeze(0),
                z_beta=config.z_beta,
                cliff_threshold=config.cliff_threshold,
            )
            return _fill_disocclusions_triton_thin(rgb_pair, warped_z_b, valid_u8, smooth_passes=3)[0]
        warped_rgb_b, warped_z_b, valid_b = _forward_splat_1d_triton(
            rgb,
            shift_px.unsqueeze(0),
            z_priority.unsqueeze(0),
            z_beta=config.z_beta,
            cliff_threshold=config.cliff_threshold,
        )
        if config.fill_method == "telea" and not fast_live:
            return _fill_disocclusions_telea(warped_rgb_b[0], warped_z_b[0], valid_b[0])
        method: Literal["mirror", "stretch"] = "stretch" if config.fill_method == "stretch" else "mirror"
        return _fill_disocclusions_triton(warped_rgb_b, warped_z_b, valid_b, method=method, smooth_passes=3)[0]

    warped_rgb, warped_z, valid = _forward_splat_1d(
        rgb,
        shift_px,
        z_priority,
        z_beta=config.z_beta,
        cliff_threshold=config.cliff_threshold,
    )
    if config.fill_method == "telea" and not fast_live:
        return _fill_disocclusions_telea(warped_rgb, warped_z, valid)
    method = "stretch" if config.fill_method == "stretch" else "mirror"
    return _fill_disocclusions_gpu(
        warped_rgb,
        warped_z,
        valid,
        method=method,
        smooth_passes=3,
    )


def warp_symmetric_pair(
    rgb: torch.Tensor,
    half_disp: torch.Tensor,
    z_priority: torch.Tensor,
    config: StereoConfig,
    fast_live: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched 2-eye symmetric warp using fused Triton forward-splat + disocclusion fill on CUDA."""
    if (config.fill_method != "telea" or fast_live) and _HAS_TRITON and rgb.is_cuda:
        _, h, w = rgb.shape
        shifts_b = torch.stack([half_disp, -half_disp], dim=0)
        z_b = z_priority.unsqueeze(0).expand(2, h, w)
        if THIN_OBJECT_FILL and config.fill_method != "stretch":
            rgb_pair, warped_z_b, valid_u8 = _forward_splat_1d_triton_thin(
                rgb,
                shifts_b,
                z_b,
                z_beta=config.z_beta,
                cliff_threshold=config.cliff_threshold,
            )
            out_b = _fill_disocclusions_triton_thin(rgb_pair, warped_z_b, valid_u8, smooth_passes=3)
            return out_b[0], out_b[1]
        warped_rgb_b, warped_z_b, valid_b = _forward_splat_1d_triton(
            rgb,
            shifts_b,
            z_b,
            z_beta=config.z_beta,
            cliff_threshold=config.cliff_threshold,
        )
        method: Literal["mirror", "stretch"] = "stretch" if config.fill_method == "stretch" else "mirror"
        out_b = _fill_disocclusions_triton(warped_rgb_b, warped_z_b, valid_b, method=method, smooth_passes=3)
        return out_b[0], out_b[1]
    left = warp_eye(rgb, half_disp, z_priority, config, fast_live=fast_live)
    right = warp_eye(rgb, -half_disp, z_priority, config, fast_live=fast_live)
    return left, right


def _apply_edge_crop(
    left: torch.Tensor,
    right: torch.Tensor,
    margin_px: int,
    antialias: bool = True,
    out_hw: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop small horizontal stereo border margins (preserving aspect ratio) and resize.

    Resizes back to the input size, or straight to ``out_hw`` when given (live fullscreen:
    one resample to the display eye size instead of crop->native then native->display).
    """
    _, h, w = left.shape
    margin_x = min(max(0, int(margin_px)), w // 10)
    if margin_x <= 1:
        return left, right
    margin_y = int(round(margin_x * (h / w)))
    y0, y1 = margin_y, h - margin_y
    x0, x1 = margin_x, w - margin_x
    if y1 - y0 < 16 or x1 - x0 < 16:
        return left, right

    pair = torch.stack([left[:, y0:y1, x0:x1], right[:, y0:y1, x0:x1]], dim=0)
    size = (int(out_hw[0]), int(out_hw[1])) if out_hw is not None else (h, w)
    resized = F.interpolate(pair, size=size, mode="bilinear", align_corners=False, antialias=antialias)
    resized.clamp_(0.0, 1.0)
    return resized[0], resized[1]


def compute_canvas_eye_size(
    src_w: int,
    src_h: int,
    canvas_w: int,
    canvas_h: int,
    aspect_mode: str = "fit",
) -> tuple[int, int]:
    """Return exact per-eye ``(tw, th)`` size rendered inside ``(canvas_w, canvas_h)``."""
    cw = max(4, int(canvas_w))
    ch = max(4, int(canvas_h))
    half_w = cw // 2
    iw = max(2, int(src_w))
    ih = max(2, int(src_h))
    if aspect_mode == "fill":
        return half_w, ch
    if aspect_mode == "half_sbs":
        scale = min(cw / float(iw), ch / float(ih))
        virt_w = max(2, int(round(iw * scale)))
        virt_h = max(2, int(round(ih * scale)))
        return max(2, min(half_w, int(round(virt_w / 2.0)))), max(2, min(ch, virt_h))
    scale = min(half_w / float(iw), ch / float(ih))
    return max(2, min(half_w, int(round(iw * scale)))), max(2, min(ch, int(round(ih * scale))))


def render_stereo_pair_tensor(
    rgb: torch.Tensor,
    inv_depth: torch.Tensor,
    config: StereoConfig,
    normalizer: TemporalDepthNormalizer | None = None,
    target_eye_wh: tuple[int, int] | None = None,
    fast_live: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthesize (left_eye, right_eye) ``(3, H, W)`` float32 tensors directly on GPU/device.

    Zero CPU roundtrips — ideal for real-time live window/webcam SBS streaming.
    When ``target_eye_wh`` is provided and smaller than native RGB, warps directly at the
    display eye size for 3-6x higher GPU throughput with identical on-screen sharpness.
    When it is larger (same aspect, ``fast_live``), the edge crop resamples straight to that
    size so ``compose_stereo_canvas_gpu`` needs no second resize.
    """
    _, h, w = rgb.shape
    pre_resized = False
    if target_eye_wh is not None:
        tw, th = int(target_eye_wh[0]), int(target_eye_wh[1])
        if 32 <= tw < w or 32 <= th < h:
            tw = min(w, max(32, tw))
            th = min(h, max(32, th))
            rgb = F.interpolate(rgb.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False)[0]
            h, w = th, tw
            pre_resized = True

    if inv_depth.shape[-2:] != (h, w):
        # Make the frame contiguous once here; the Triton splat's own .contiguous() is then a no-op.
        if rgb.is_cuda:
            rgb = rgb.contiguous()
        inv_depth = _upsample_inv_depth(inv_depth, rgb, h, w)

    total_disp, z_priority = compute_disparity_and_priority(inv_depth, config, normalizer)

    if config.warp_mode == "left_fixed":
        left = rgb
        right = warp_eye(rgb, -total_disp, z_priority, config, fast_live=fast_live)
        shift_factor = 1.0
    else:
        half_disp = 0.5 * total_disp
        left, right = warp_symmetric_pair(
            rgb, half_disp, z_priority, config, fast_live=fast_live
        )
        shift_factor = 0.5

    if config.edge_mode == "crop":
        margin_key = (w, round(float(config.stereo_strength_pct), 2), round(float(config.pop_out), 2))
        if (
            normalizer is not None
            and normalizer.locked_edge_margin is not None
            and normalizer._locked_margin_key == margin_key
        ):
            edge_margin = normalizer.locked_edge_margin
        else:
            if config.depth_mode == "adaptive":
                pop = float(np.clip(config.pop_out, 0.0, 1.0))
                max_rel = max(pop, 1.0 - pop)
                edge_margin = int(round(shift_factor * max_rel * (config.stereo_strength_pct / 100.0) * w))
            else:
                sample = total_disp.abs().reshape(-1)[:: max(1, total_disp.numel() // 50000)]
                edge_margin = int(round(shift_factor * float(torch.quantile(sample, 0.95).item())))
            edge_margin = min(edge_margin, w // 12)
            if normalizer is not None:
                normalizer.locked_edge_margin = edge_margin
                normalizer._locked_margin_key = margin_key
        if edge_margin > 1:
            out_hw = None
            if fast_live and target_eye_wh is not None and not pre_resized:
                ttw, tth = int(target_eye_wh[0]), int(target_eye_wh[1])
                same_aspect = abs(ttw - round(tth * w / float(h))) <= 1  # "fit" (not fill / half-SBS)
                if ttw >= w and tth >= h and (ttw, tth) != (w, h) and same_aspect:
                    out_hw = (tth, ttw)
            left, right = _apply_edge_crop(left, right, edge_margin, antialias=not fast_live, out_hw=out_hw)

    return left, right


def render_stereo_pair(
    rgb_u8: np.ndarray,
    inv_depth: torch.Tensor,
    config: StereoConfig,
    normalizer: TemporalDepthNormalizer | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthesize (left_eye, right_eye) tensors ``(3, H, W)`` float32 in [0, 1]."""
    device = inv_depth.device
    rgb = (
        torch.from_numpy(np.ascontiguousarray(rgb_u8))
        .to(device, non_blocking=True)
        .permute(2, 0, 1)
        .float()
        .div_(255.0)
    )
    return render_stereo_pair_tensor(rgb, inv_depth, config, normalizer=normalizer)


def compose_stereo_canvas_gpu(
    left: torch.Tensor,
    right: torch.Tensor,
    canvas_w: int,
    canvas_h: int,
    aspect_mode: str = "fit",
    swap_eyes: bool = False,
) -> np.ndarray:
    """Fast GPU composer packing (left, right) into an active-height ``(th, canvas_w, 3)`` uint8 RGB strip.

    Omits empty black letterbox rows above/below the stereo strip (centered on the black canvas),
    cutting 4K PCIe transfer and CPU Tkinter blit overhead by ~2-5x with identical pixel output.
    """
    if swap_eyes:
        left, right = right, left

    cw = max(4, int(canvas_w))
    ch = max(4, int(canvas_h))
    half_w = cw // 2
    _, ih, iw = left.shape

    if aspect_mode == "fill":
        tw, th = half_w, ch
    elif aspect_mode == "half_sbs":
        scale = min(cw / float(iw), ch / float(ih))
        virt_w = max(2, int(round(iw * scale)))
        virt_h = max(2, int(round(ih * scale)))
        tw = max(1, min(half_w, int(round(virt_w / 2.0))))
        th = max(1, min(ch, virt_h))
    else:
        scale = min(half_w / float(iw), ch / float(ih))
        tw = max(1, min(half_w, int(round(iw * scale))))
        th = max(1, min(ch, int(round(ih * scale))))

    if (th, tw) != (ih, iw):
        pair = F.interpolate(
            torch.stack([left, right], dim=0), size=(th, tw), mode="bilinear", align_corners=False
        )
        l_t, r_t = pair[0].contiguous(), pair[1].contiguous()
    else:
        l_t, r_t = left.contiguous(), right.contiguous()

    ox = (half_w - tw) // 2
    if _HAS_TRITON and l_t.is_cuda:
        if tw == half_w and cw == 2 * half_w:
            strip = torch.empty((th, cw, 3), device=l_t.device, dtype=torch.uint8)
        else:
            strip = torch.zeros((th, cw, 3), device=l_t.device, dtype=torch.uint8)
        grid = (triton.cdiv(tw, 256), th)
        _pack_sbs_u8_kernel[grid](l_t, r_t, strip, th, tw, half_w, cw, ox, BLOCK_W=256, num_warps=4)
        host_slot = _get_pinned_canvas_slot(th, cw)
        host_slot.copy_(strip, non_blocking=False)
        return host_slot.numpy()

    l_u8 = (l_t.clamp(0.0, 1.0) * 255.0).round().byte()
    r_u8 = (r_t.clamp(0.0, 1.0) * 255.0).round().byte()
    if tw == half_w and cw == 2 * half_w:
        strip = torch.cat([l_u8, r_u8], dim=2).permute(1, 2, 0).contiguous()
    else:
        strip = torch.zeros((th, cw, 3), device=l_t.device, dtype=torch.uint8)
        strip[:, ox : ox + tw] = l_u8.permute(1, 2, 0)
        strip[:, half_w + ox : half_w + ox + tw] = r_u8.permute(1, 2, 0)
    if l_t.is_cuda:
        host_slot = _get_pinned_canvas_slot(th, cw)
        host_slot.copy_(strip, non_blocking=False)
        return host_slot.numpy()
    return strip.cpu().numpy()


def compose_stereo_output(
    left: torch.Tensor,
    right: torch.Tensor,
    sbs_format: SBSFormat,
) -> np.ndarray:
    """Pack (left, right) ``(3, H, W)`` float32 tensors into an RGB uint8 ``(H_out, W_out, 3)`` array."""
    _, h, w = left.shape

    if sbs_format == "full_sbs":
        # Full resolution Side-by-Side (e.g., 3840x1080 for 1080p) — ideal for XREAL/VITURE/Quest/AVP
        out = torch.cat([left, right], dim=2)
    elif sbs_format == "cross_eye_sbs":
        # Right | Left for cross-eye free-viewing
        out = torch.cat([right, left], dim=2)
    elif sbs_format == "half_sbs":
        # Half-width Side-by-Side (e.g., 1920x1080) — squeezed horizontally 50% per eye
        half_w = max(2, (w // 2) // 2 * 2)
        pair = torch.stack([left, right], dim=0)
        sq = F.interpolate(pair, size=(h, half_w), mode="bilinear", align_corners=False, antialias=True)
        out = torch.cat([sq[0], sq[1]], dim=2)
    elif sbs_format == "top_bottom":
        # Over-Under / Top-Bottom (Left on top, Right on bottom, full resolution W x 2H)
        out = torch.cat([left, right], dim=1)
    elif sbs_format == "anaglyph":
        # Duboise-inspired clean Red-Cyan Anaglyph (Left -> Red, Right -> Green + Blue)
        out = torch.stack([left[0], right[1], right[2]], dim=0)
    else:
        raise ValueError(f"Unsupported SBS format: {sbs_format}")

    # Guarantee even width and height for H.264 yuv420p encoding
    oh, ow = out.shape[1], out.shape[2]
    oh_even = oh - (oh % 2)
    ow_even = ow - (ow % 2)
    if oh_even != oh or ow_even != ow:
        out = out[:, :oh_even, :ow_even]

    return (out.clamp(0.0, 1.0).permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()


def colorize_inverse_depth(inv_depth: torch.Tensor) -> np.ndarray:
    """Render inverse depth as a high-contrast Turbo RGB uint8 visualization (red=near, blue=far)."""
    from matplotlib import colormaps

    arr = torch.nan_to_num(inv_depth.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    lo = float(torch.quantile(arr.reshape(-1)[:: max(1, arr.numel() // 50000)], 0.02).item())
    hi = float(torch.quantile(arr.reshape(-1)[:: max(1, arr.numel() // 50000)], 0.98).item())
    norm = ((arr - lo) / max(hi - lo, 1e-5)).clamp(0.0, 1.0)
    idx = (norm * 255.0).round().long().clamp(0, 255).cpu().numpy()
    lut = (colormaps["turbo"](np.linspace(0, 1, 256))[:, :3] * 255.0).astype(np.uint8)
    return lut[idx]


def output_dimensions(width: int, height: int, sbs_format: SBSFormat) -> tuple[int, int]:
    """Return exact even (out_width, out_height) produced by ``compose_stereo_output``."""
    if sbs_format in ("full_sbs", "cross_eye_sbs"):
        ow, oh = width * 2, height
    elif sbs_format == "half_sbs":
        half_w = max(2, (width // 2) // 2 * 2)
        ow, oh = half_w * 2, height
    elif sbs_format == "top_bottom":
        ow, oh = width, height * 2
    elif sbs_format == "anaglyph":
        ow, oh = width, height
    else:
        raise ValueError(f"Unsupported SBS format: {sbs_format}")
    return ow - (ow % 2), oh - (oh % 2)
