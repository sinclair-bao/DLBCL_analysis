#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""显示方向与坐标。内部使用 RAS，保存时换回 CT.nii.gz 的原始体素编号。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 与 scripts/gui/display_utils.py 的放射科方向一致：画面左为患者右。


def orient_axial(sl: np.ndarray) -> np.ndarray:
    return np.rot90(sl, 1)[:, ::-1]


def orient_coronal(sl: np.ndarray) -> np.ndarray:
    return sl.T[::-1, ::-1]


def orient_sagittal(sl: np.ndarray) -> np.ndarray:
    return sl.T[::-1, :]


def display_to_voxel(
    view: str,
    col: float,
    row: float,
    i: int,
    j: int,
    k: int,
    shape: tuple[int, int, int],
) -> tuple[int, int, int]:
    nx, ny, nz = shape
    col_i = int(np.clip(round(col), 0, _cols(view, shape) - 1))
    row_i = int(np.clip(round(row), 0, _rows(view, shape) - 1))
    if view == "axial":
        ii, jj, kk = nx - 1 - col_i, ny - 1 - row_i, k
    elif view == "coronal":
        ii, jj, kk = nx - 1 - col_i, j, nz - 1 - row_i
    else:
        ii, jj, kk = i, col_i, nz - 1 - row_i
    return (
        int(np.clip(ii, 0, nx - 1)),
        int(np.clip(jj, 0, ny - 1)),
        int(np.clip(kk, 0, nz - 1)),
    )


def voxel_to_display(
    view: str,
    i: int,
    j: int,
    k: int,
    shape: tuple[int, int, int],
) -> tuple[float, float]:
    nx, ny, nz = shape
    if view == "axial":
        return float(nx - 1 - i), float(ny - 1 - j)
    if view == "coronal":
        return float(nx - 1 - i), float(nz - 1 - k)
    return float(j), float(nz - 1 - k)


def _cols(view: str, shape: tuple[int, int, int]) -> int:
    nx, ny, _nz = shape
    return ny if view == "sagittal" else nx


def _rows(view: str, shape: tuple[int, int, int]) -> int:
    _nx, ny, nz = shape
    return ny if view == "axial" else nz


def map_index(
    index: tuple[int, int, int],
    src_shape: tuple[int, int, int],
    ornt: np.ndarray,
) -> tuple[int, int, int]:
    """把一个体素编号从 ornt 的输入网格映到输出网格。ornt 与 nibabel.apply_orientation 相同。"""
    out = [0, 0, 0]
    table = np.asarray(ornt, dtype=int)
    for out_ax, (in_ax, direction) in enumerate(table):
        src = int(index[int(in_ax)])
        if int(direction) < 0:
            src = int(src_shape[int(in_ax)]) - 1 - src
        out[out_ax] = src
    return out[0], out[1], out[2]


def map_box(
    i0: int, i1: int, j0: int, j1: int, k0: int, k1: int,
    src_shape: tuple[int, int, int],
    ornt: np.ndarray,
) -> tuple[int, int, int, int, int, int]:
    """轴对齐框经 90 度换轴或翻转后仍是轴对齐框。"""
    corners = []
    for i in (i0, i1):
        for j in (j0, j1):
            for k in (k0, k1):
                corners.append(map_index((i, j, k), src_shape, ornt))
    arr = np.asarray(corners, dtype=int)
    lo = arr.min(axis=0)
    hi = arr.max(axis=0)
    return int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2])


def voxel_center_mm(affine: np.ndarray, i: int, j: int, k: int) -> tuple[float, float, float]:
    xyz = np.asarray(affine, dtype=np.float64) @ np.array([i, j, k, 1.0], dtype=np.float64)
    return float(xyz[0]), float(xyz[1]), float(xyz[2])


@dataclass
class Box:
    """RAS 规范网格上的闭区间框，三个数轴都含端点。"""

    i0: int
    i1: int
    j0: int
    j1: int
    k0: int
    k1: int

    def normalized(self) -> "Box":
        return Box(
            min(self.i0, self.i1), max(self.i0, self.i1),
            min(self.j0, self.j1), max(self.j0, self.j1),
            min(self.k0, self.k1), max(self.k0, self.k1),
        )

    def slice_inside(self, plane: str, i: int, j: int, k: int) -> bool:
        box = self.normalized()
        if plane == "axial":
            return box.k0 <= k <= box.k1
        if plane == "coronal":
            return box.j0 <= j <= box.j1
        return box.i0 <= i <= box.i1

    def apply_drag(
        self,
        plane: str,
        start: tuple[int, int, int],
        end: tuple[int, int, int],
        *,
        reset_fixed: bool,
    ) -> "Box":
        """拖动只改该断面的两个轴。新框才把第三轴收成当前一层。"""
        cur = self.normalized()
        if plane == "axial":
            i0, i1 = sorted((start[0], end[0]))
            j0, j1 = sorted((start[1], end[1]))
            k0, k1 = (start[2], start[2]) if reset_fixed else (cur.k0, cur.k1)
            return Box(i0, i1, j0, j1, k0, k1)
        if plane == "coronal":
            i0, i1 = sorted((start[0], end[0]))
            k0, k1 = sorted((start[2], end[2]))
            j0, j1 = (start[1], start[1]) if reset_fixed else (cur.j0, cur.j1)
            return Box(i0, i1, j0, j1, k0, k1)
        j0, j1 = sorted((start[1], end[1]))
        k0, k1 = sorted((start[2], end[2]))
        i0, i1 = (start[0], start[0]) if reset_fixed else (cur.i0, cur.i1)
        return Box(i0, i1, j0, j1, k0, k1)

    def translated(self, plane: str, start: tuple[int, int, int], end: tuple[int, int, int]) -> "Box":
        """选中后拖内部：只平移这个断面上的两个轴，大小和第三轴不变。"""
        box = self.normalized()
        if plane == "axial":
            di, dj = end[0] - start[0], end[1] - start[1]
            return Box(box.i0 + di, box.i1 + di, box.j0 + dj, box.j1 + dj, box.k0, box.k1)
        if plane == "coronal":
            di, dk = end[0] - start[0], end[2] - start[2]
            return Box(box.i0 + di, box.i1 + di, box.j0, box.j1, box.k0 + dk, box.k1 + dk)
        dj, dk = end[1] - start[1], end[2] - start[2]
        return Box(box.i0, box.i1, box.j0 + dj, box.j1 + dj, box.k0 + dk, box.k1 + dk)

    def resized(self, edge: str, end: tuple[int, int, int]) -> "Box":
        """拖边缘或角：只改被抓住的那一条或两条边。"""
        box = self.normalized()
        i0, i1, j0, j1, k0, k1 = box.i0, box.i1, box.j0, box.j1, box.k0, box.k1
        if "i0" in edge:
            i0 = end[0]
        if "i1" in edge:
            i1 = end[0]
        if "j0" in edge:
            j0 = end[1]
        if "j1" in edge:
            j1 = end[1]
        if "k0" in edge:
            k0 = end[2]
        if "k1" in edge:
            k1 = end[2]
        return Box(i0, i1, j0, j1, k0, k1).normalized()
