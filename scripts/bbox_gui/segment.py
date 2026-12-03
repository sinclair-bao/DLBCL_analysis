#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""在三维框内按 41% SUVmax 提取与最大体素相连的病灶。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from geometry import Box

FRACTION = 0.41
_STRUCT = np.ones((3, 3, 3), dtype=int)


@dataclass
class SegmentResult:
    suv_max: float
    threshold: float
    voxel_count: int
    component: np.ndarray  # bool，与 pet 同形


def segment_suv41(
    pet: np.ndarray,
    box: Box,
    fraction: float = FRACTION,
    allowed: np.ndarray | None = None,
) -> SegmentResult:
    """框外一律不取。框内只保留含 SUVmax 体素的 26 连通域，且 SUV >= fraction * SUVmax。"""
    src = np.asarray(pet, dtype=np.float32)
    region = box.normalized()
    component = np.zeros(src.shape, dtype=bool)
    sub = src[region.i0:region.i1 + 1, region.j0:region.j1 + 1, region.k0:region.k1 + 1]
    finite = np.isfinite(sub)
    if allowed is not None:
        finite &= np.asarray(allowed[region.i0:region.i1 + 1, region.j0:region.j1 + 1, region.k0:region.k1 + 1], dtype=bool)
    if not np.any(finite):
        return SegmentResult(0.0, 0.0, 0, component)
    values = np.where(finite, sub, -np.inf)
    flat = int(np.argmax(values))
    suv_max = float(values.ravel()[flat])
    if not np.isfinite(suv_max) or suv_max <= 0:
        return SegmentResult(float(suv_max) if np.isfinite(suv_max) else 0.0, 0.0, 0, component)
    threshold = float(fraction) * suv_max
    hot = finite & (sub >= threshold)
    labeled, ncc = ndimage.label(hot, structure=_STRUCT)
    if ncc == 0:
        return SegmentResult(suv_max, threshold, 0, component)
    local = np.unravel_index(flat, sub.shape)
    keep = int(labeled[local])
    if keep == 0:
        return SegmentResult(suv_max, threshold, 0, component)
    chosen = labeled == keep
    component[region.i0:region.i1 + 1, region.j0:region.j1 + 1, region.k0:region.k1 + 1] = chosen
    return SegmentResult(suv_max, threshold, int(np.count_nonzero(chosen)), component)


def segment_from_seed(
    pet: np.ndarray,
    seed: tuple[int, int, int],
    spacing: tuple[float, float, float],
    fraction: float = FRACTION,
) -> tuple[Box | None, SegmentResult]:
    """从种子点爬到附近峰值，再向外长出较松的边界，最后在边界内取 41% SUVmax。"""
    src = np.asarray(pet, dtype=np.float32)
    empty = SegmentResult(0.0, 0.0, 0, np.zeros(src.shape, dtype=bool))
    i, j, k = (int(seed[0]), int(seed[1]), int(seed[2]))
    if not (0 <= i < src.shape[0] and 0 <= j < src.shape[1] and 0 <= k < src.shape[2]):
        return None, empty
    seed_value = float(src[i, j, k])
    if not np.isfinite(seed_value) or seed_value <= 0:
        return None, empty
    peak = _climb(src, (i, j, k), spacing, radius_mm=80.0)
    suv_max = float(src[peak])
    if not np.isfinite(suv_max) or suv_max <= 0:
        return None, empty
    outer = np.zeros(src.shape, dtype=bool)
    for loose in (0.25, 0.30, 0.35, 0.41):
        grown = _grow(src, peak, loose * suv_max, spacing, radius_mm=80.0, cap=80_000)
        outer = grown
        if int(np.count_nonzero(grown)) < 80_000:
            break
    if not np.any(outer):
        return None, empty
    coords = np.argwhere(outer)
    box = Box(
        int(coords[:, 0].min()), int(coords[:, 0].max()),
        int(coords[:, 1].min()), int(coords[:, 1].max()),
        int(coords[:, 2].min()), int(coords[:, 2].max()),
    )
    return box, segment_suv41(src, box, fraction=fraction, allowed=outer)


def _climb(
    src: np.ndarray,
    seed: tuple[int, int, int],
    spacing: tuple[float, float, float],
    radius_mm: float,
) -> tuple[int, int, int]:
    sx, sy, sz = spacing
    origin = seed
    limit = float(radius_mm) ** 2
    ci, cj, ck = seed
    for _ in range(500):
        best = None
        best_value = float(src[ci, cj, ck])
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    if di == dj == dk == 0:
                        continue
                    ni, nj, nk = ci + di, cj + dj, ck + dk
                    if not (0 <= ni < src.shape[0] and 0 <= nj < src.shape[1] and 0 <= nk < src.shape[2]):
                        continue
                    dist = ((ni - origin[0]) * sx) ** 2 + ((nj - origin[1]) * sy) ** 2 + ((nk - origin[2]) * sz) ** 2
                    if dist > limit:
                        continue
                    value = float(src[ni, nj, nk])
                    if np.isfinite(value) and value > best_value:
                        best_value = value
                        best = (ni, nj, nk)
        if best is None:
            return ci, cj, ck
        ci, cj, ck = best
    return ci, cj, ck


def _grow(
    src: np.ndarray,
    peak: tuple[int, int, int],
    threshold: float,
    spacing: tuple[float, float, float],
    radius_mm: float,
    cap: int,
) -> np.ndarray:
    from collections import deque

    chosen = np.zeros(src.shape, dtype=bool)
    if float(src[peak]) < threshold:
        return chosen
    sx, sy, sz = spacing
    limit = float(radius_mm) ** 2
    queue: deque[tuple[int, int, int]] = deque([peak])
    chosen[peak] = True
    count = 1
    while queue:
        ci, cj, ck = queue.popleft()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    if di == dj == dk == 0:
                        continue
                    ni, nj, nk = ci + di, cj + dj, ck + dk
                    if not (0 <= ni < src.shape[0] and 0 <= nj < src.shape[1] and 0 <= nk < src.shape[2]):
                        continue
                    if chosen[ni, nj, nk]:
                        continue
                    value = float(src[ni, nj, nk])
                    if not np.isfinite(value) or value < threshold:
                        continue
                    dist = ((ni - peak[0]) * sx) ** 2 + ((nj - peak[1]) * sy) ** 2 + ((nk - peak[2]) * sz) ** 2
                    if dist > limit:
                        continue
                    chosen[ni, nj, nk] = True
                    count += 1
                    queue.append((ni, nj, nk))
                    if count >= cap:
                        return chosen
    return chosen


def self_check() -> str:
    """不读磁盘的分割自检，供调试菜单和测试共用。"""
    pet = np.zeros((12, 12, 8), dtype=np.float32)
    pet[5:8, 5:8, 3:6] = 5
    pet[6, 6, 4] = 10
    pet[2, 2, 1] = 9
    pet[0, 0, 0] = 20
    box = Box(2, 10, 2, 10, 1, 7)
    result = segment_suv41(pet, box)
    if result.voxel_count <= 0 or not result.component[6, 6, 4]:
        raise RuntimeError("自检失败：最大体素没有进入 mask")
    if result.component[2, 2, 1] or result.component[0, 0, 0]:
        raise RuntimeError("自检失败：框外或不相连的高摄取被写进了 mask")
    if abs(result.threshold - 4.1) > 1e-4:
        raise RuntimeError(f"自检失败：阈值应为 4.1，实际 {result.threshold}")
    if result.component[5, 5, 3] != (5 >= result.threshold):
        raise RuntimeError("自检失败：41% 阈值没有作用在相连区域上")
    seeded = np.zeros((20, 20, 10), dtype=np.float32)
    seeded[8:14, 8:14, 4:8] = 6
    seeded[10, 10, 5] = 12
    seeded[2, 2, 2] = 30
    seed_box, seed_result = segment_from_seed(seeded, (9, 9, 5), (1.0, 1.0, 1.0))
    if seed_box is None or not seed_result.component[10, 10, 5] or seed_result.component[2, 2, 2]:
        raise RuntimeError("自检失败：种子点没有停在附近病灶，或把远处高摄取画了进来")
    return (
        f"自检通过：SUVmax={result.suv_max:.1f}，阈值={result.threshold:.2f}，"
        f"体素={result.voxel_count}"
    )
