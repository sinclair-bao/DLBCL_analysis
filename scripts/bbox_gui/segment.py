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


def segment_suv41(pet: np.ndarray, box: Box, fraction: float = FRACTION) -> SegmentResult:
    """框外一律不取。框内只保留含 SUVmax 体素的 26 连通域，且 SUV >= fraction * SUVmax。"""
    src = np.asarray(pet, dtype=np.float32)
    region = box.normalized()
    component = np.zeros(src.shape, dtype=bool)
    sub = src[region.i0:region.i1 + 1, region.j0:region.j1 + 1, region.k0:region.k1 + 1]
    finite = np.isfinite(sub)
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
    return (
        f"自检通过：SUVmax={result.suv_max:.1f}，阈值={result.threshold:.2f}，"
        f"体素={result.voxel_count}"
    )
