#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""把阅片程序里的笔刷、画笔和多边形用到当前病灶上。"""

from __future__ import annotations

import copy
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mask_ops import paint_disk  # noqa: E402
from roi_draw import (  # noqa: E402
    apply_closed_paths,
    contours_from_label,
    nearest_anchor,
    replace_slice_with_paths,
)

from geometry import Box
from storage import Lesion, lesion_from_box
from volume import StudyVolume


@dataclass
class EditResult:
    lesions: list
    selected: int | None
    dirty: bool = False
    changed: bool = False
    message: str = ""
    polygon_failed: bool = False


@dataclass
class _Snap:
    mask: np.ndarray
    lesions: list
    selected: int | None


class SliceEditor:
    """当前层上的三种修改。坐标是画面上的列、行，和原来的 roi_draw 一致。"""

    def __init__(self) -> None:
        self.tool = "box"
        self.undo_stack: list[_Snap] = []
        self.pen_points: list[tuple[float, float]] = []
        self.pen_plane = "axial"
        self.pen_ijk = (0, 0, 0)
        self.pen_placing = False
        self._ignore_until = 0.0
        self._ignored_click = None
        self._last_brush_point = None
        self.poly_paths: list[np.ndarray] = []
        self.poly_plane = "axial"
        self.poly_ijk = (0, 0, 0)
        self.poly_label = 0
        self._poly_drag: tuple[int, int] | None = None
        self._poly_base: np.ndarray | None = None
        self._poly_undo = False
        self._poly_moved = False
        self._stroke = False
        self._stroke_erase = False

    def reset(self) -> None:
        self.tool = "box"
        self.undo_stack.clear()
        self.clear_pen()
        self.clear_polygon()
        self._stroke = False
        self._ignore_until = 0.0
        self._ignored_click = None
        self._last_brush_point = None

    def clear_pen(self) -> None:
        self.pen_points = []
        self.pen_placing = False

    def clear_polygon(self) -> None:
        self.poly_paths = []
        self._poly_drag = None
        self._poly_base = None
        self._poly_undo = False
        self._poly_moved = False

    def same_pen_slice(self, ijk: tuple[int, int, int]) -> bool:
        return self._same(self.pen_plane, self.pen_ijk, ijk)

    def same_poly_slice(self, ijk: tuple[int, int, int]) -> bool:
        return self._same(self.poly_plane, self.poly_ijk, ijk)

    def load_polygon(self, study: StudyVolume, plane: str, ijk: tuple[int, int, int], label: int) -> bool:
        i, j, k = ijk
        paths = contours_from_label(
            study.mask, plane, i, j, k, int(label), epsilon=0.5, max_points=200
        ) if label > 0 else []
        if not paths:
            self.clear_polygon()
            return False
        self.poly_paths = paths
        self.poly_plane = plane
        self.poly_ijk = ijk
        self.poly_label = int(label)
        self._poly_drag = None
        self._poly_base = None
        self._poly_undo = False
        return True

    def handle(
        self,
        study: StudyVolume,
        lesions: list[Lesion],
        selected: int | None,
        ijk: tuple[int, int, int],
        plane: str,
        col: float,
        row: float,
        phase: str,
        button: str,
        *,
        radius: int,
        subtract: bool,
        pen_tolerance: float,
    ) -> EditResult:
        if self.tool == "brush":
            return self._brush(
                study, lesions, selected, ijk, plane, col, row, phase, button == "right", radius
            )
        if self.tool == "pen" and button == "left":
            return self._pen(
                study, lesions, selected, ijk, plane, col, row, phase, subtract, pen_tolerance
            )
        if self.tool == "polygon" and button == "left":
            return self._polygon(study, lesions, selected, ijk, plane, col, row, phase)
        return EditResult(lesions, selected)

    def undo(self, study: StudyVolume, lesions: list[Lesion], selected: int | None) -> EditResult:
        had_pen = bool(self.pen_points)
        self.clear_pen()
        self._poly_drag = None
        self._poly_base = None
        self._poly_undo = False
        if had_pen:
            return EditResult(lesions, selected, changed=True, message="已取消未闭合画笔，已完成的修改保留")
        if not self.undo_stack:
            return EditResult(
                lesions, selected, changed=had_pen,
                message="" if had_pen else "没有可撤销的修改",
            )
        snap = self.undo_stack.pop()
        study.mask = snap.mask
        return EditResult(snap.lesions, snap.selected, dirty=True, changed=True, message="已撤销")

    def _brush(
        self, study, lesions, selected, ijk, plane, col, row, phase, erase, radius
    ) -> EditResult:
        if phase == "click" and self._duplicate_click(plane, col, row, ijk, erase):
            return EditResult(lesions, selected)
        if not selected:
            return EditResult(lesions, selected, message="请先在表格中选中要修改的病灶")
        i, j, k = ijk
        if phase in ("start", "click") and not self._stroke:
            self._push(study, lesions, selected)
            self._stroke = True
            self._stroke_erase = erase
            self._last_brush_point = None
        if phase == "finish":
            self._ignore_until = time.monotonic() + 0.25
            self._ignored_click = (plane, float(col), float(row), ijk, self.tool, bool(erase))
            if self._stroke:
                label = 0 if erase else int(selected or 0)
                self._paint_brush(study.mask, plane, i, j, k, col, row, radius, label, int(selected or 0))
            return self._finish_brush(study, lesions, selected)
        if not self._stroke:
            return EditResult(lesions, selected)
        label = 0 if erase else int(selected)
        self._paint_brush(study.mask, plane, i, j, k, col, row, radius, label, int(selected or 0))
        if phase == "click":
            return self._finish_brush(study, lesions, selected)
        return EditResult(lesions, selected, dirty=True, changed=True)

    def _duplicate_click(self, plane, col, row, ijk, action):
        if time.monotonic() >= self._ignore_until or self._ignored_click is None:
            return False
        p, x, y, old, tool, previous_action = self._ignored_click
        return tool == self.tool and previous_action == bool(action) and p == plane and self._same(plane, old, ijk) and float(np.hypot(x-col,y-row)) < 0.5

    def _paint_brush(self, mask, plane, i, j, k, col, row, radius, label, selected):
        start = self._last_brush_point or (col, row)
        steps = max(1, int(np.ceil(max(abs(col-start[0]),abs(row-start[1])) * 2)))
        for t in np.linspace(0,1,steps+1):
            x,y = start[0]+t*(col-start[0]), start[1]+t*(row-start[1])
            _paint_selected(mask,plane,i,j,k,x,y,radius,label,selected)
        self._last_brush_point = (col,row)

    def _finish_brush(self, study, lesions, selected) -> EditResult:
        if not self._stroke:
            return EditResult(lesions, selected)
        self._stroke = False
        self._last_brush_point = None
        if not self.undo_stack or np.array_equal(study.mask, self.undo_stack[-1].mask):
            if self.undo_stack:
                self.undo_stack.pop()
            return EditResult(lesions, selected)
        lesions, selected = _sync(study, lesions, selected)
        return EditResult(lesions, selected, dirty=True, changed=True)

    def _pen(
        self, study, lesions, selected, ijk, plane, col, row, phase, subtract, tolerance
    ) -> EditResult:
        if not selected:
            return EditResult(lesions, selected, message="请先在表格中选中要修改的病灶")
        if phase == "click":
            if self._duplicate_click(plane, col, row, ijk, subtract):
                return EditResult(lesions, selected)
            if (
                len(self.pen_points) >= 3
                and plane == self.pen_plane
                and self.same_pen_slice(ijk)
                and _hits(self.pen_points[0], col, row, tolerance)
            ):
                self.pen_points.append(self.pen_points[0])
                self.pen_placing = False
                return self._commit_pen(study, lesions, selected, subtract)
            if plane != self.pen_plane or not self.same_pen_slice(ijk):
                self.pen_points = []
            self.pen_plane = plane
            self.pen_ijk = ijk
            self.pen_placing = True
            self.pen_points.append((float(col), float(row)))
            return EditResult(lesions, selected, changed=True)
        if phase == "start":
            if self.pen_placing and self.pen_points and plane == self.pen_plane and self.same_pen_slice(ijk):
                return EditResult(lesions, selected)
            self.pen_placing = False
            self.pen_plane = plane
            self.pen_ijk = ijk
            self.pen_points = [(float(col), float(row))]
            return EditResult(lesions, selected, changed=True)
        if phase == "move":
            if plane != self.pen_plane or not self.pen_points or self.pen_placing:
                return EditResult(lesions, selected)
            lx, ly = self.pen_points[-1]
            if float(np.hypot(lx - col, ly - row)) < 1.5:
                return EditResult(lesions, selected)
            self.pen_points.append((float(col), float(row)))
            return EditResult(lesions, selected, changed=True)
        if phase == "finish":
            self._ignore_until = time.monotonic() + 0.25
            self._ignored_click = (plane, float(col), float(row), ijk, self.tool, bool(subtract))
            if self.pen_placing:
                return EditResult(lesions, selected, changed=True)
            if len(self.pen_points) >= 3 and plane == self.pen_plane and self.same_pen_slice(ijk):
                return self._commit_pen(study, lesions, selected, subtract)
            self.clear_pen()
            return EditResult(lesions, selected, changed=True, message="没有连成封闭图形，这一笔已取消")
        return EditResult(lesions, selected)

    def _commit_pen(self, study, lesions, selected, subtract: bool) -> EditResult:
        points = np.asarray(self.pen_points, dtype=np.float64)
        plane, ijk = self.pen_plane, self.pen_ijk
        self.clear_pen()
        if len(points) < 3 or not selected:
            return EditResult(lesions, selected, changed=True)
        self._push(study, lesions, selected)
        changed = apply_closed_paths(
            study.mask, plane, ijk[0], ijk[1], ijk[2], [points],
            label=int(selected), subtract=subtract,
        )
        _protect_other_labels(study.mask, self.undo_stack[-1].mask, int(selected))
        if np.array_equal(study.mask, self.undo_stack[-1].mask):
            self.undo_stack.pop()
            return EditResult(lesions, selected, changed=True, message="这个封闭区域没有改变当前病灶")
        lesions, selected = _sync(study, lesions, selected)
        return EditResult(lesions, selected, dirty=True, changed=True)

    def _polygon(self, study, lesions, selected, ijk, plane, col, row, phase) -> EditResult:
        if plane != self.poly_plane or not self.same_poly_slice(ijk) or not self.poly_paths:
            return EditResult(lesions, selected)
        if phase in ("start", "click"):
            hit = nearest_anchor(self.poly_paths, col, row, radius=10.0)
            if hit is None:
                return EditResult(lesions, selected)
            self._poly_drag = hit
            self._poly_base = study.mask.copy()
            self._poly_moved = False
            self._push(study, lesions, selected)
            self._poly_undo = True
            if phase == "click":
                return self._cancel_poly_drag(study, lesions, selected)
            return EditResult(lesions, selected)
        if phase == "move":
            if self._poly_drag is None:
                return EditResult(lesions, selected)
            ox, oy = self.poly_paths[self._poly_drag[0]][self._poly_drag[1]]
            if not self._poly_moved and float(np.hypot(ox - col, oy - row)) < 0.75:
                return EditResult(lesions, selected)
            self._poly_moved = True
            self._move_anchor(study, col, row)
            return EditResult(lesions, selected, dirty=True, changed=True)
        if phase == "finish":
            if not self._poly_undo:
                return EditResult(lesions, selected)
            if self._poly_moved:
                self._move_anchor(study, col, row)
            if not self._poly_moved:
                return self._cancel_poly_drag(study, lesions, selected)
            self._poly_drag = None
            self._poly_base = None
            self._poly_undo = False
            lesions, selected = _sync(study, lesions, selected)
            return EditResult(lesions, selected, dirty=True, changed=True)
        return EditResult(lesions, selected)

    def finish_polygon(self, study, lesions, selected):
        if not self._poly_undo:
            return EditResult(lesions, selected)
        if not self._poly_moved:
            return self._cancel_poly_drag(study, lesions, selected)
        self._poly_drag = None
        self._poly_base = None
        self._poly_undo = False
        lesions, selected = _sync(study, lesions, selected)
        return EditResult(lesions, selected, dirty=True, changed=True)

    def _cancel_poly_drag(self, study, lesions, selected) -> EditResult:
        if self._poly_undo and self.undo_stack:
            self.undo_stack.pop()
        if self._poly_base is not None:
            study.mask = self._poly_base
        self._poly_drag = None
        self._poly_base = None
        self._poly_undo = False
        self._poly_moved = False
        return EditResult(lesions, selected, changed=True)

    def _move_anchor(self, study: StudyVolume, col: float, row: float) -> None:
        if self._poly_drag is None or self._poly_base is None:
            return
        pi, idx = self._poly_drag
        paths = [np.array(path, dtype=np.float64, copy=True) for path in self.poly_paths]
        paths[pi][idx, 0] = float(col)
        paths[pi][idx, 1] = float(row)
        self.poly_paths = paths
        study.mask = self._poly_base.copy()
        i, j, k = self.poly_ijk
        replace_slice_with_paths(study.mask, self.poly_plane, i, j, k, paths, self.poly_label)
        _protect_other_labels(study.mask, self._poly_base, self.poly_label)

    def _push(self, study: StudyVolume, lesions: list[Lesion], selected: int | None) -> None:
        self.undo_stack.append(_Snap(study.mask.copy(), copy.deepcopy(lesions), selected))
        while len(self.undo_stack) > 1 and (
            len(self.undo_stack) > 20 or sum(s.mask.nbytes for s in self.undo_stack) > 256 * 1024 * 1024
        ):
            self.undo_stack.pop(0)

    @staticmethod
    def _same(plane: str, saved: tuple[int, int, int], ijk: tuple[int, int, int]) -> bool:
        if plane == "axial":
            return saved[2] == ijk[2]
        if plane == "coronal":
            return saved[1] == ijk[1]
        return saved[0] == ijk[0]


def _hits(start: tuple[float, float], col: float, row: float, tolerance: float) -> bool:
    return float(np.hypot(start[0] - col, start[1] - row)) <= float(np.clip(tolerance, 1.5, 4.0))


def _protect_other_labels(current, previous, selected):
    other = (previous != 0) & (previous != selected)
    current[other] = previous[other]


def _paint_selected(mask, plane, i, j, k, col, row, radius, label, selected):
    # Draw on a slice-sized candidate and copy back only selected/background voxels.
    if plane == "axial":
        sl = mask[:, :, k]
    elif plane == "coronal":
        sl = mask[:, j, :]
    else:
        sl = mask[i, :, :]
    previous = sl.copy()
    paint_disk(mask, plane, i, j, k, col, row, radius, label)
    allowed = previous == selected if label == 0 else ((previous == 0) | (previous == selected))
    sl[~allowed] = previous[~allowed]


def _sync(study: StudyVolume, lesions: list[Lesion], selected: int | None) -> tuple[list[Lesion], int | None]:
    # Retain intentionally empty lesions, and update the edited lesion's final bounds.
    out = []
    for item in lesions:
        idx = np.argwhere(study.mask == item.lesion_id)
        count = len(idx)
        if item.lesion_id == selected:
            box = item.box
            if count:
                lo, hi = idx.min(axis=0), idx.max(axis=0)
                box = Box(int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2]))
            values = study.pet[study.mask == item.lesion_id]
            values = values[np.isfinite(values)]
            suv = float(values.max()) if values.size else 0.0
            item = lesion_from_box(study, item.lesion_id, box, suv, 0.0, count)
            item.method = "manual"
        else:
            item.voxel_count = count
        out.append(item)
    return sorted(out, key=lambda item: item.lesion_id), selected
