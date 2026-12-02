#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""三个断面。左键拖矩形，滚轮翻层，右键平移。框在三个断面上是同一个。"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget
from scipy import ndimage

from geometry import Box, display_to_voxel, orient_axial, orient_coronal, orient_sagittal, voxel_to_display

_PALETTE = np.array(
    [
        [1.00, 0.28, 0.22],
        [0.20, 0.82, 0.38],
        [0.28, 0.56, 1.00],
        [1.00, 0.55, 0.12],
        [0.72, 0.38, 1.00],
        [0.10, 0.86, 0.86],
        [0.95, 0.78, 0.18],
        [0.95, 0.40, 0.68],
    ],
    dtype=np.float32,
)
_SELECTED = np.array([1.00, 0.92, 0.20], dtype=np.float32)


def _hot(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    denom = max(vmax - vmin, 1e-6)
    safe = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=vmin, posinf=vmax, neginf=vmin)
    n = np.clip((safe - vmin) / denom, 0.0, 1.0)
    return np.stack(
        [np.clip(n * 3.0, 0.0, 1.0), np.clip(n * 3.0 - 1.0, 0.0, 1.0), np.clip(n * 3.0 - 2.0, 0.0, 1.0)],
        axis=-1,
    )


def compose_slice(
    ct: np.ndarray,
    pet: np.ndarray,
    mask: np.ndarray | None,
    *,
    mode: str,
    wl: float,
    ww: float,
    suv_min: float,
    suv_max: float,
    fusion: float,
    selected_label: int,
    outline: bool = False,
    hide_label: int = 0,
) -> np.ndarray:
    lo = wl - max(ww, 1.0) / 2.0
    hi = wl + max(ww, 1.0) / 2.0
    ct_safe = np.nan_to_num(np.asarray(ct, dtype=np.float32), nan=lo, posinf=hi, neginf=lo)
    gray_v = np.clip((ct_safe - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    gray = np.stack([gray_v, gray_v, gray_v], axis=-1)
    pet_rgb = _hot(pet, suv_min, suv_max)
    if mode == "ct":
        rgb = gray
    elif mode == "pet":
        rgb = pet_rgb
    else:
        weight = np.clip(pet_rgb.max(axis=-1), 0.0, 1.0) * float(np.clip(fusion, 0.0, 1.0))
        rgb = gray * (1.0 - weight[..., None]) + pet_rgb * weight[..., None]
    if mask is not None and np.any(mask):
        labels = np.unique(mask)
        for lid in labels:
            lid = int(lid)
            if lid <= 0 or lid == int(hide_label):
                continue
            color = _SELECTED if lid == selected_label else _PALETTE[(lid - 1) % len(_PALETTE)]
            hit = mask == lid
            if outline:
                eroded = ndimage.binary_erosion(hit)
                edge = hit & ~eroded
                if not np.any(edge):
                    edge = hit
                rgb[ndimage.binary_dilation(edge)] = color
            else:
                alpha = 0.55 if lid == selected_label else 0.38
                rgb[hit] = rgb[hit] * (1.0 - alpha) + color * alpha
    return np.clip(rgb, 0.0, 1.0)


def slice_marks(
    mask: np.ndarray | None,
    plane: str,
    i: int,
    j: int,
    k: int,
    selected_label: int = 0,
) -> list[tuple[str, float, float, str]]:
    """当前层每个病灶的编号，放在该层病灶的中心。"""
    if mask is None:
        return []
    if plane == "axial":
        sl, orient = mask[:, :, k], orient_axial
    elif plane == "coronal":
        sl, orient = mask[:, j, :], orient_coronal
    else:
        sl, orient = mask[i, :, :], orient_sagittal
    shown = orient(sl)
    marks: list[tuple[str, float, float, str]] = []
    for lid in [int(v) for v in np.unique(shown) if int(v) > 0]:
        rows, cols = np.nonzero(shown == lid)
        if rows.size == 0:
            continue
        color = _SELECTED if lid == selected_label else _PALETTE[(lid - 1) % len(_PALETTE)]
        hex_color = "#{:02x}{:02x}{:02x}".format(*(int(channel * 255) for channel in color))
        marks.append((str(lid), float(cols.mean()), float(rows.mean()), hex_color))
    return marks


class NavViewBox(pg.ViewBox):
    """滚轮留给翻层。拉框时右键平移；笔刷时右键留给擦除，其它工具右键撤销。"""

    slice_scroll = Signal(int)
    undo_clicked = Signal()

    def __init__(self) -> None:
        super().__init__(lockAspect=True, invertY=True, enableMenu=False)
        self.setMouseEnabled(x=True, y=True)
        self.disableAutoRange()
        self.wheel_slices = 1
        self._wheel_acc = 0
        self.edit_tool = "box"

    def wheelEvent(self, ev, axis=None) -> None:
        delta = ev.angleDelta().y()
        if delta:
            self._wheel_acc += int(delta)
            notches = int(self._wheel_acc / 120)
            self._wheel_acc -= notches * 120
            if notches:
                self.slice_scroll.emit(notches * max(int(self.wheel_slices), 1))
        elif ev.pixelDelta().y():
            self.slice_scroll.emit((1 if ev.pixelDelta().y() > 0 else -1) * max(int(self.wheel_slices), 1))
        ev.accept()

    def mouseClickEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.RightButton and self.edit_tool != "brush":
            self.undo_clicked.emit()
            ev.accept()
            return
        ev.ignore()

    def mouseDragEvent(self, ev, axis=None) -> None:
        if ev.button() != Qt.MouseButton.RightButton:
            ev.ignore()
            return
        ev.accept()
        diff = ev.pos() - ev.lastPos()
        transform = self.childGroup.transform().inverted()[0]
        moved = transform.map(diff) - transform.map(pg.Point(0, 0))
        self._resetTarget()
        self.translateBy(x=moved.x(), y=moved.y())


class DrawImage(pg.ImageItem):
    pressed = Signal(object, str)
    dragged = Signal(object, object, str)
    finished = Signal(object, object, str)

    def __init__(self) -> None:
        super().__init__(axisOrder="row-major")
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)

    def _which(self, ev) -> str:
        return "right" if ev.button() == Qt.MouseButton.RightButton else "left"

    def mouseClickEvent(self, ev) -> None:
        if ev.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self.pressed.emit(ev.pos(), self._which(ev))
            ev.accept()
        else:
            ev.ignore()

    def mouseDragEvent(self, ev) -> None:
        if ev.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            ev.ignore()
            return
        ev.accept()
        which = self._which(ev)
        if ev.isStart():
            self.dragged.emit(ev.buttonDownPos(), ev.pos(), which)
        elif ev.isFinish():
            self.finished.emit(ev.buttonDownPos(), ev.pos(), which)
        else:
            self.dragged.emit(ev.buttonDownPos(), ev.pos(), which)


class PlaneView(QWidget):
    slice_changed = Signal(str, int)
    crosshair = Signal(str, int, int, int)
    box_dragged = Signal(str, tuple, tuple, bool)
    tool_event = Signal(str, float, float, str, str)
    undo_requested = Signal()

    def __init__(self, plane: str, title: str, left_mark: str, right_mark: str) -> None:
        super().__init__()
        self.plane = plane
        self._shape = (1, 1, 1)
        self._index = (0, 0, 0)
        self._col_mm = 1.0
        self._row_mm = 1.0
        self._drag_start: tuple[int, int, int] | None = None
        self._edit_tool = "box"
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("#101010")
        self.box = NavViewBox()
        self.graphics.addItem(self.box)
        self.image = DrawImage()
        self.box.addItem(self.image)
        self.hline = pg.InfiniteLine(angle=0, pen=pg.mkPen("#5ec8ff", width=1))
        self.vline = pg.InfiniteLine(angle=90, pen=pg.mkPen("#5ec8ff", width=1))
        self.rect = pg.PlotCurveItem(pen=pg.mkPen("#ffd24a", width=2))
        self.pen_line = pg.PlotCurveItem(pen=pg.mkPen("#7dff6a", width=1))
        self.pen_marks = pg.ScatterPlotItem(pxMode=True)
        self.poly_line = pg.PlotCurveItem(pen=pg.mkPen("#ffe14a", width=1))
        self.poly_anchors = pg.ScatterPlotItem(
            pxMode=True, size=4, symbol="s",
            pen=pg.mkPen("#ffe14a", width=1), brush=pg.mkBrush(0, 0, 0, 0),
        )
        self._marks: list[pg.TextItem] = []
        for item in (self.hline, self.vline, self.rect, self.pen_line, self.pen_marks, self.poly_line, self.poly_anchors):
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.box.addItem(item)
        self.box.undo_clicked.connect(self.undo_requested.emit)
        self.image.pressed.connect(self._on_press)
        self.image.dragged.connect(self._on_drag)
        self.image.finished.connect(self._on_finish)
        self.box.slice_scroll.connect(self._on_wheel)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._on_slider)
        self.caption = QLabel(title)
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(self.caption)
        layout.addWidget(self.graphics, 1)
        row = QWidget()
        labels = QHBoxLayout(row)
        labels.setContentsMargins(8, 0, 8, 0)
        left = QLabel(left_mark)
        right = QLabel(right_mark)
        right.setAlignment(Qt.AlignmentFlag.AlignRight)
        labels.addWidget(left)
        labels.addStretch(1)
        labels.addWidget(right)
        layout.addWidget(row)
        layout.addWidget(self.slider)

    def set_edit_tool(self, tool: str) -> None:
        self._edit_tool = tool
        self.box.edit_tool = tool
        buttons = Qt.MouseButton.LeftButton
        if tool == "brush":
            buttons |= Qt.MouseButton.RightButton
        self.image.setAcceptedMouseButtons(buttons)

    def pen_tolerance(self) -> float:
        try:
            px, py = self.box.viewPixelSize()
            tol = max(5.0 * float(px), 5.0 * float(py)) / self._col_mm
        except Exception:
            tol = 2.5
        return float(np.clip(tol, 1.5, 4.0))

    def show_pen(self, points: list[tuple[float, float]]) -> None:
        if len(points) < 1:
            self.pen_line.setData([], [])
            self.pen_marks.setData([], [])
            return
        xs = [p[0] * self._col_mm + self._col_mm / 2.0 for p in points]
        ys = [p[1] * self._row_mm + self._row_mm / 2.0 for p in points]
        self.pen_line.setData(xs, ys)
        mark_x = [xs[0]]
        mark_y = [ys[0]]
        pens = [pg.mkPen("#7dff6a", width=1)]
        if len(points) > 1 and float(np.hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1])) > 0.5:
            mark_x.append(xs[-1])
            mark_y.append(ys[-1])
            pens.append(pg.mkPen("#ffb020", width=1))
        self.pen_marks.setData(
            x=mark_x, y=mark_y, symbol="s", size=8,
            pen=pens, brush=pg.mkBrush(0, 0, 0, 0),
        )

    def show_polygon(self, paths: list[np.ndarray]) -> None:
        xs: list[float] = []
        ys: list[float] = []
        ax: list[float] = []
        ay: list[float] = []
        for path in paths:
            pts = np.asarray(path, dtype=np.float64)
            if len(pts) == 0:
                continue
            cols = pts[:, 0] * self._col_mm + self._col_mm / 2.0
            rows = pts[:, 1] * self._row_mm + self._row_mm / 2.0
            xs.extend(cols.tolist())
            ys.extend(rows.tolist())
            if len(pts) >= 2:
                xs.append(float(cols[0]))
                ys.append(float(rows[0]))
            xs.append(np.nan)
            ys.append(np.nan)
            ax.extend(cols.tolist())
            ay.extend(rows.tolist())
        self.poly_line.setData(xs, ys)
        self.poly_anchors.setData(ax, ay)

    def set_wheel_slices(self, count: int) -> None:
        self.box.wheel_slices = max(int(count), 1)

    def set_image(
        self,
        rgb: np.ndarray,
        shape: tuple[int, int, int],
        index: tuple[int, int, int],
        col_mm: float,
        row_mm: float,
        maximum: int,
        title: str,
    ) -> None:
        self._shape = shape
        self._index = index
        self._col_mm = max(float(col_mm), 1e-3)
        self._row_mm = max(float(row_mm), 1e-3)
        self.caption.setText(title)
        self.image.setImage(np.ascontiguousarray(rgb), autoLevels=False)
        rows, cols = rgb.shape[:2]
        self.image.setRect(QRectF(0, 0, cols * self._col_mm, rows * self._row_mm))
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(maximum, 0))
        axis = {"axial": 2, "coronal": 1, "sagittal": 0}[self.plane]
        self.slider.setValue(int(index[axis]))
        self.slider.blockSignals(False)

    def show_crosshair(self, i: int, j: int, k: int) -> None:
        col, row = voxel_to_display(self.plane, i, j, k, self._shape)
        self.vline.setPos(col * self._col_mm + self._col_mm / 2.0)
        self.hline.setPos(row * self._row_mm + self._row_mm / 2.0)

    def show_box(self, box: Box | None, i: int, j: int, k: int) -> None:
        if box is None:
            self.rect.setData([], [])
            return
        region = box.normalized()
        corners = {
            "axial": (
                (region.i0, region.j0, k),
                (region.i1, region.j0, k),
                (region.i1, region.j1, k),
                (region.i0, region.j1, k),
            ),
            "coronal": (
                (region.i0, j, region.k0),
                (region.i1, j, region.k0),
                (region.i1, j, region.k1),
                (region.i0, j, region.k1),
            ),
            "sagittal": (
                (i, region.j0, region.k0),
                (i, region.j1, region.k0),
                (i, region.j1, region.k1),
                (i, region.j0, region.k1),
            ),
        }[self.plane]
        xs, ys = [], []
        for voxel in list(corners) + [corners[0]]:
            col, row = voxel_to_display(self.plane, *voxel, self._shape)
            xs.append(col * self._col_mm + self._col_mm / 2.0)
            ys.append(row * self._row_mm + self._row_mm / 2.0)
        inside = region.slice_inside(self.plane, i, j, k)
        color = "#ffd24a" if inside else "#8d8260"
        self.rect.setPen(pg.mkPen(color, width=2, style=Qt.PenStyle.SolidLine if inside else Qt.PenStyle.DashLine))
        self.rect.setData(xs, ys)

    def show_marks(self, marks: list[tuple[str, float, float, str]]) -> None:
        for item in self._marks:
            self.box.removeItem(item)
        self._marks = []
        font = QFont()
        font.setPixelSize(16)
        font.setBold(True)
        for text, col, row, color in marks:
            item = pg.TextItem(text, color=color, anchor=(0.5, 0.5))
            item.setFont(font)
            item.setPos(col * self._col_mm + self._col_mm / 2.0, row * self._row_mm + self._row_mm / 2.0)
            item.setZValue(40)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.box.addItem(item)
            self._marks.append(item)

    def _pixel(self, pos) -> tuple[float, float]:
        return float(pos.x()) / self._col_mm, float(pos.y()) / self._row_mm

    def _voxel(self, pos) -> tuple[int, int, int]:
        col, row = self._pixel(pos)
        i, j, k = self._index
        return display_to_voxel(self.plane, col, row, i, j, k, self._shape)

    def _emit_tool(self, pos, phase: str, button: str) -> None:
        col, row = self._pixel(pos)
        self.tool_event.emit(self.plane, col, row, phase, button)

    def _on_press(self, pos, button: str = "left") -> None:
        if self._edit_tool != "box":
            self._emit_tool(pos, "click", button)
            return
        if button != "left":
            return
        voxel = self._voxel(pos)
        self.crosshair.emit(self.plane, *voxel)

    def _on_drag(self, start, pos, button: str = "left") -> None:
        if self._edit_tool != "box":
            phase = "start" if self._drag_start is None else "move"
            self._drag_start = self._voxel(start)
            self._emit_tool(pos, phase, button)
            return
        if button != "left":
            return
        start_voxel = self._voxel(start)
        end_voxel = self._voxel(pos)
        if self._drag_start is None:
            self._drag_start = start_voxel
        self.box_dragged.emit(self.plane, self._drag_start, end_voxel, False)

    def _on_finish(self, start, pos, button: str = "left") -> None:
        if self._edit_tool != "box":
            self._drag_start = None
            self._emit_tool(pos, "finish", button)
            return
        if button != "left":
            self._drag_start = None
            return
        start_voxel = self._drag_start or self._voxel(start)
        end_voxel = self._voxel(pos)
        moved = start_voxel != end_voxel
        self._drag_start = None
        if moved:
            self.box_dragged.emit(self.plane, start_voxel, end_voxel, True)
        else:
            self.crosshair.emit(self.plane, *end_voxel)

    def _on_wheel(self, step: int) -> None:
        axis = {"axial": 2, "coronal": 1, "sagittal": 0}[self.plane]
        current = self._index[axis]
        self.slice_changed.emit(self.plane, int(np.clip(current + step, 0, self.slider.maximum())))

    def _on_slider(self, value: int) -> None:
        self.slice_changed.emit(self.plane, int(value))


def slice_rgb(volume_ct, volume_pet, volume_mask, plane, i, j, k, **style) -> np.ndarray:
    if plane == "axial":
        ct, pet = volume_ct[:, :, k], volume_pet[:, :, k]
        mask = None if volume_mask is None else volume_mask[:, :, k]
        orient = orient_axial
    elif plane == "coronal":
        ct, pet = volume_ct[:, j, :], volume_pet[:, j, :]
        mask = None if volume_mask is None else volume_mask[:, j, :]
        orient = orient_coronal
    else:
        ct, pet = volume_ct[i, :, :], volume_pet[i, :, :]
        mask = None if volume_mask is None else volume_mask[i, :, :]
        orient = orient_sagittal
    return compose_slice(orient(ct), orient(pet), None if mask is None else orient(mask), **style)
