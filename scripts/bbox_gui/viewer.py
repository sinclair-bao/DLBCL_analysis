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


def _pet_color(values: np.ndarray, vmin: float, vmax: float, gray: bool) -> np.ndarray:
    denom = max(vmax - vmin, 1e-6)
    safe = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=vmin, posinf=vmax, neginf=vmin)
    n = np.clip((safe - vmin) / denom, 0.0, 1.0)
    if gray:
        return np.stack([n, n, n], axis=-1)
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
    pet_gray: bool = False,
) -> np.ndarray:
    lo = wl - max(ww, 1.0) / 2.0
    hi = wl + max(ww, 1.0) / 2.0
    ct_safe = np.nan_to_num(np.asarray(ct, dtype=np.float32), nan=lo, posinf=hi, neginf=lo)
    gray_v = np.clip((ct_safe - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    gray = np.stack([gray_v, gray_v, gray_v], axis=-1)
    pet_rgb = _pet_color(pet, suv_min, suv_max, pet_gray)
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


def _square_loops(xs, ys, half: float) -> tuple[list[float], list[float]]:
    """用折线画空心方块，避免 ScatterPlotItem 在像素模式下把视图矩形画崩。"""
    out_x: list[float] = []
    out_y: list[float] = []
    for x, y in zip(xs, ys):
        x = float(x)
        y = float(y)
        out_x.extend((x - half, x + half, x + half, x - half, x - half, np.nan))
        out_y.extend((y - half, y - half, y + half, y + half, y - half, np.nan))
    return out_x, out_y


_THIN_GRAB = 12.0
_THIN_CENTER = 4.0


def _wheel_delta(ev) -> int:
    """滚轮一步的纵向分量。场景事件用 delta()，普通窗口事件用 angleDelta()。"""
    angle = getattr(ev, "angleDelta", None)
    if callable(angle):
        return int(angle().y())
    delta = getattr(ev, "delta", None)
    if callable(delta):
        return int(delta())
    return 0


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
        # 这里收到的是 QGraphicsSceneWheelEvent，只有 delta()，没有 angleDelta()。
        delta = _wheel_delta(ev)
        if delta:
            self._wheel_acc += int(delta)
            notches = int(self._wheel_acc / 120)
            self._wheel_acc -= notches * 120
            if notches:
                self.slice_scroll.emit(notches * max(int(self.wheel_slices), 1))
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
        self.setAutoDownsample(True)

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


class BoxHandleCurve(pg.PlotCurveItem):
    """Handle drags also work outside the image rectangle."""
    def __init__(self, owner):
        super().__init__(pen=pg.mkPen("#ffd24a", width=1))
        self.owner = owner
        self.setClickable(True, width=12)

    def hoverEvent(self, ev):
        if ev.isExit():
            return
        pos = self.owner.image.mapFromScene(ev.scenePos())
        if self.owner._handle_hit(pos.x(), pos.y()) is not None:
            ev.acceptDrags(Qt.MouseButton.LeftButton)
            ev.acceptClicks(Qt.MouseButton.LeftButton)

    def mouseClickEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self.owner._on_press(self.owner.image.mapFromScene(ev.scenePos()))
            ev.accept()
        else:
            ev.ignore()

    def mouseDragEvent(self, ev):
        if ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()
        start = self.owner.image.mapFromScene(ev.buttonDownScenePos())
        end = self.owner.image.mapFromScene(ev.scenePos())
        if ev.isFinish():
            self.owner._on_finish(start, end)
        else:
            self.owner._on_drag(start, end)


class PlaneView(QWidget):
    slice_changed = Signal(str, int)
    crosshair = Signal(str, int, int, int)
    box_dragged = Signal(str, tuple, tuple, bool)
    box_anchor = Signal(str, tuple, str)
    box_select = Signal(bool)
    box_picked = Signal(int)
    seed_clicked = Signal(str, int, int, int)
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
        self._seed_mode = False
        self._region: Box | None = None
        self._hits: list[tuple[int, Box]] = []
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("#0c1015")
        self.box = NavViewBox()
        self.graphics.addItem(self.box)
        self.image = DrawImage()
        self.box.addItem(self.image)
        self.image.setAutoDownsample(True)
        self.hline = pg.InfiniteLine(angle=0, pen=pg.mkPen("#5ec8ff", width=1))
        self.vline = pg.InfiniteLine(angle=90, pen=pg.mkPen("#5ec8ff", width=1))
        self.rect = pg.PlotCurveItem(pen=pg.mkPen("#ffd24a", width=2))
        self.others = pg.PlotCurveItem(pen=pg.mkPen("#8d8260", width=1))
        self.handles = BoxHandleCurve(self)
        self.pen_line = pg.PlotCurveItem(pen=pg.mkPen("#7dff6a", width=1))
        self.pen_start = pg.PlotCurveItem(pen=pg.mkPen("#7dff6a", width=1))
        self.pen_end = pg.PlotCurveItem(pen=pg.mkPen("#ffb020", width=1))
        self.poly_line = pg.PlotCurveItem(pen=pg.mkPen("#ffe14a", width=1))
        self.poly_anchors = pg.PlotCurveItem(pen=pg.mkPen("#ffe14a", width=1))
        self._marks: list[pg.TextItem] = []
        for item in (
            self.hline, self.vline, self.others, self.rect, self.handles, self.pen_line,
            self.pen_start, self.pen_end, self.poly_line, self.poly_anchors,
        ):
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.box.addItem(item)
        self.handles.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self._drag_offset = (0, 0, 0)
        self.box.undo_clicked.connect(self.undo_requested.emit)
        self.image.pressed.connect(self._on_press)
        self.image.dragged.connect(self._on_drag)
        self.image.finished.connect(self._on_finish)
        self.box.slice_scroll.connect(self._on_wheel)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._on_slider)
        self.caption = QLabel(title)
        self.caption.setStyleSheet("color: #aebed0; font-weight: 600; padding: 5px; background: #1b2530; border-radius: 4px;")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(7)
        layout.addWidget(self.caption)
        layout.addWidget(self.graphics, 1)
        row = QWidget()
        labels = QHBoxLayout(row)
        labels.setContentsMargins(8, 0, 8, 0)
        left = QLabel(left_mark)
        right = QLabel(right_mark)
        for mark in (left, right):
            mark.setStyleSheet("color: #788da3; font-size: 11px; font-weight: 600;")
        right.setAlignment(Qt.AlignmentFlag.AlignRight)
        labels.addWidget(left)
        labels.addStretch(1)
        labels.addWidget(right)
        layout.addWidget(row)
        layout.addWidget(self.slider)

    def set_seed_mode(self, on: bool) -> None:
        self._seed_mode = bool(on)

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

    def _mark_half(self) -> float:
        return max(self._col_mm, self._row_mm) * 2.0

    def show_pen(self, points: list[tuple[float, float]]) -> None:
        if len(points) < 1:
            self.pen_line.setData([], [])
            self.pen_start.setData([], [])
            self.pen_end.setData([], [])
            return
        xs = [p[0] * self._col_mm + self._col_mm / 2.0 for p in points]
        ys = [p[1] * self._row_mm + self._row_mm / 2.0 for p in points]
        self.pen_line.setData(xs, ys)
        half = self._mark_half()
        self.pen_start.setData(*_square_loops([xs[0]], [ys[0]], half))
        if len(points) > 1 and float(np.hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1])) > 0.5:
            self.pen_end.setData(*_square_loops([xs[-1]], [ys[-1]], half))
        else:
            self.pen_end.setData([], [])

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
        self.poly_anchors.setData(*_square_loops(ax, ay, self._mark_half()))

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
        # 浮点 0–1 且关闭自动色阶时，pyqtgraph 绘制会因缺少 levels 失败，三个断面都是空白。
        shown = np.clip(np.asarray(rgb, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
        # Auto-downsampling averages uint8 RGB into floats. Explicit byte-scale
        # levels are required for that render path, including small/HiDPI views.
        self.image.setImage(np.ascontiguousarray(shown), autoLevels=False, levels=(0, 255))
        rows, cols = rgb.shape[:2]
        self.image.setRect(QRectF(0, 0, cols * self._col_mm, rows * self._row_mm))
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(maximum, 0))
        axis = {"axial": 2, "coronal": 1, "sagittal": 0}[self.plane]
        self.slider.setValue(int(index[axis]))
        self.slider.blockSignals(False)

    def set_crosshair_visible(self, on: bool) -> None:
        self.hline.setVisible(on)
        self.vline.setVisible(on)

    def show_crosshair(self, i: int, j: int, k: int) -> None:
        col, row = voxel_to_display(self.plane, i, j, k, self._shape)
        self.vline.setPos(col * self._col_mm + self._col_mm / 2.0)
        self.hline.setPos(row * self._row_mm + self._row_mm / 2.0)

    def _display_bounds(self, region: Box, i: int, j: int, k: int) -> tuple[float, float, float, float]:
        """这一层上框的外沿，单位是显示像素。闭区间体素各算一整格。"""
        corners = {
            "axial": (
                (region.i0, region.j0, k),
                (region.i1, region.j1, k),
            ),
            "coronal": (
                (region.i0, j, region.k0),
                (region.i1, j, region.k1),
            ),
            "sagittal": (
                (i, region.j0, region.k0),
                (i, region.j1, region.k1),
            ),
        }[self.plane]
        cols, rows = [], []
        for voxel in corners:
            col, row = voxel_to_display(self.plane, *voxel, self._shape)
            cols.append(col)
            rows.append(row)
        return min(cols), max(cols), min(rows), max(rows)

    def _outline_mm(self, region: Box, i: int, j: int, k: int) -> tuple[list[float], list[float]]:
        c0, c1, r0, r1 = self._display_bounds(region, i, j, k)
        x0, x1 = c0 * self._col_mm, (c1 + 1.0) * self._col_mm
        y0, y1 = r0 * self._row_mm, (r1 + 1.0) * self._row_mm
        return [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]

    def show_box(self, box: Box | None, i: int, j: int, k: int, *, selected: bool = False) -> None:
        self.show_boxes([], box, None, selected, i, j, k)

    def show_boxes(
        self,
        lesions: list[tuple[int, Box]],
        active: Box | None,
        active_id: int | None,
        selected: bool,
        i: int,
        j: int,
        k: int,
    ) -> None:
        """当前层与框相交才画。选中的框用外沿，长宽包含两端整格体素。"""
        self._hits = []
        loops_x: list[float] = []
        loops_y: list[float] = []
        seen: set[int] = set()
        for lesion_id, box in lesions:
            if active_id is not None and lesion_id == active_id:
                continue
            if lesion_id in seen:
                continue
            seen.add(lesion_id)
            region = box.normalized()
            if not region.slice_inside(self.plane, i, j, k):
                continue
            self._hits.append((int(lesion_id), region))
            xs, ys = self._outline_mm(region, i, j, k)
            loops_x.extend(xs)
            loops_y.extend(ys)
            loops_x.append(np.nan)
            loops_y.append(np.nan)
        self.others.setData(loops_x, loops_y)
        if active is None:
            self._region = None
            self.rect.setData([], [])
            self.handles.setData([], [])
            return
        region = active.normalized()
        if not region.slice_inside(self.plane, i, j, k):
            self._region = None
            self.rect.setData([], [])
            self.handles.setData([], [])
            return
        self._region = region
        if active_id is not None and active_id not in seen:
            self._hits.append((int(active_id), region))
        xs, ys = self._outline_mm(region, i, j, k)
        self.rect.setPen(pg.mkPen("#ffd24a" if selected else "#8d8260", width=2 if selected else 1))
        self.rect.setData(xs, ys)
        if selected:
            self.handles.setData(*_square_loops(*self._handle_points(xs, ys), self._mark_half()))
        else:
            self.handles.setData([], [])

    def _handle_points(self, xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
        """Keep opposite handles at least 18 screen pixels apart at every zoom."""
        hx, hy = list(xs[:4]), list(ys[:4])
        if len(hx) < 4:
            return hx, hy
        px, py = self.box.viewPixelSize()
        shift_x = max(0.0, (18 * abs(float(px)) - abs(xs[1]-xs[0])) / 2)
        shift_y = max(0.0, (18 * abs(float(py)) - abs(ys[2]-ys[0])) / 2)
        if shift_x:
            hx = [xs[0]-shift_x,xs[1]+shift_x,xs[2]+shift_x,xs[3]-shift_x]
        if shift_y:
            hy = [ys[0]-shift_y,ys[1]-shift_y,ys[2]+shift_y,ys[3]+shift_y]
        return hx, hy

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
        # 鼠标位置已经是图像自己的像素坐标。间距只用于把框画到毫米网格上。
        return float(pos.x()), float(pos.y())

    def _edge_table(self, region: Box) -> tuple[tuple[str, float, str], ...]:
        plane = self.plane
        i, j, k = self._index
        shape = self._shape
        if plane == "axial":
            return (
                ("i0", voxel_to_display(plane, region.i0, region.j0, k, shape)[0], "col"),
                ("i1", voxel_to_display(plane, region.i1, region.j0, k, shape)[0], "col"),
                ("j0", voxel_to_display(plane, region.i0, region.j0, k, shape)[1], "row"),
                ("j1", voxel_to_display(plane, region.i0, region.j1, k, shape)[1], "row"),
            )
        if plane == "coronal":
            return (
                ("i0", voxel_to_display(plane, region.i0, j, region.k0, shape)[0], "col"),
                ("i1", voxel_to_display(plane, region.i1, j, region.k0, shape)[0], "col"),
                ("k0", voxel_to_display(plane, region.i0, j, region.k0, shape)[1], "row"),
                ("k1", voxel_to_display(plane, region.i0, j, region.k1, shape)[1], "row"),
            )
        return (
            ("j0", voxel_to_display(plane, i, region.j0, region.k0, shape)[0], "col"),
            ("j1", voxel_to_display(plane, i, region.j1, region.k0, shape)[0], "col"),
            ("k0", voxel_to_display(plane, i, region.j0, region.k0, shape)[1], "row"),
            ("k1", voxel_to_display(plane, i, region.j0, region.k1, shape)[1], "row"),
        )

    def _covers(self, region: Box, col: float, row: float) -> bool:
        c0, c1, r0, r1 = self._display_bounds(region, *self._index)
        if c1 - c0 < 1.0:
            c0 -= _THIN_GRAB
            c1 += _THIN_GRAB
        if r1 - r0 < 1.0:
            r0 -= _THIN_GRAB
            r1 += _THIN_GRAB
        return c0 <= col <= c1 + 1.0 and r0 <= row <= r1 + 1.0

    def _thin_edge(self, axis: str, mouse: float, line: float) -> str:
        """一层厚时，线的两侧分别对应两条边。显示坐标较小的一侧，除矢状位的 j 外是较大的体素号。"""
        smaller = mouse < line
        if axis == "j" and self.plane == "sagittal":
            return "j0" if smaller else "j1"
        return f"{axis}1" if smaller else f"{axis}0"

    def _box_at(self, col: float, row: float) -> int | None:
        found: int | None = None
        best: float | None = None
        for lesion_id, region in self._hits:
            if not self._covers(region, col, row):
                continue
            c0, c1, r0, r1 = self._display_bounds(region, *self._index)
            area = (c1 - c0 + 1.0) * (r1 - r0 + 1.0)
            if best is None or area < best:
                best = area
                found = int(lesion_id)
        return found

    def _handle_hit(self, col: float, row: float) -> str | None:
        if self._region is None or not len(self.handles.getData()[0]):
            return None
        xs, ys = self._outline_mm(self._region, *self._index)
        hx, hy = self._handle_points(xs, ys)
        px, py = self.box.viewPixelSize()
        # Match the rendered square, including its spread outside a thin slab.
        tolerance_x = max(abs(float(px)) * 7, self._mark_half())
        tolerance_y = max(abs(float(py)) * 7, self._mark_half())
        names = {"axial": ("i1j1", "i0j1", "i0j0", "i1j0"),
                 "coronal": ("i1k1", "i0k1", "i0k0", "i1k0"),
                 "sagittal": ("j0k1", "j1k1", "j1k0", "j0k0")}[self.plane]
        hits = []
        for x, y, name in zip(hx, hy, names):
            dx, dy = abs(col * self._col_mm - x), abs(row * self._row_mm - y)
            if dx <= tolerance_x and dy <= tolerance_y:
                hits.append((dx / tolerance_x + dy / tolerance_y, name))
        return min(hits)[1] if hits else None

    def _drag_voxel(self, pos):
        raw = self._voxel(pos)
        return tuple(int(np.clip(raw[a] + self._drag_offset[a], 0, self._shape[a]-1)) for a in range(3))

    def _classify(self, col: float, row: float) -> str:
        """outside、inside，或抓住的边，例如 i0、j1、i0k1。

        很薄的一边不当成边，这样中心仍可拖动平移。边带不超过该边长度的四分之一。
        """
        region = self._region
        if region is None:
            return "outside"
        handle = self._handle_hit(col, row)
        if handle is not None:
            return handle
        edges = self._edge_table(region)
        cols = [coord for _name, coord, kind in edges if kind == "col"]
        rows = [coord for _name, coord, kind in edges if kind == "row"]
        cmin, cmax = min(cols), max(cols)
        rmin, rmax = min(rows), max(rows)
        width = cmax - cmin
        height = rmax - rmin
        thin_c = width < 1.0
        thin_r = height < 1.0
        tol_c = 0.0 if thin_c else min(6.0, width * 0.25)
        tol_r = 0.0 if thin_r else min(6.0, height * 0.25)
        closest: dict[str, tuple[float, str]] = {}
        if thin_c and abs(col - cmin) > _THIN_CENTER and abs(col - cmin) <= _THIN_GRAB:
            if rmin - _THIN_GRAB <= row <= rmax + 1.0 + _THIN_GRAB:
                closest["i" if self.plane != "sagittal" else "j"] = (
                    abs(col - cmin), self._thin_edge("i" if self.plane != "sagittal" else "j", col, cmin),
                )
        if thin_r and abs(row - rmin) > _THIN_CENTER and abs(row - rmin) <= _THIN_GRAB:
            axis = "k" if self.plane != "axial" else "j"
            if cmin - _THIN_GRAB <= col <= cmax + 1.0 + _THIN_GRAB:
                closest[axis] = (abs(row - rmin), self._thin_edge(axis, row, rmin))
        for name, coord, kind in edges:
            tol = tol_c if kind == "col" else tol_r
            if tol <= 0.0:
                continue
            value = col if kind == "col" else row
            other = row if kind == "col" else col
            other_min, other_max = (rmin, rmax) if kind == "col" else (cmin, cmax)
            other_tol = tol_r if kind == "col" else tol_c
            dist = abs(value - coord)
            if dist <= tol and other_min - other_tol <= other <= other_max + 1.0 + other_tol:
                axis = name[0]
                held = closest.get(axis)
                if held is None or dist < held[0]:
                    closest[axis] = (dist, name)
        near = [item[1] for item in closest.values()]
        if near:
            order = ("i0", "i1", "j0", "j1", "k0", "k1")
            return "".join(name for name in order if name in near)
        if self._covers(region, col, row):
            return "inside"
        return "outside"

    def _emit_pick(self, col: float, row: float) -> None:
        # The selected handle may lie outside the thin box's normal hit area.
        if self._handle_hit(col, row) is not None:
            return
        picked = self._box_at(col, row)
        if picked is None:
            return
        for lesion_id, region in self._hits:
            if lesion_id == picked:
                self._region = region
                break
        self.box_picked.emit(picked)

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
        if self._seed_mode:
            voxel = self._voxel(pos)
            self.seed_clicked.emit(self.plane, *voxel)
            return
        col, row = self._pixel(pos)
        self._emit_pick(col, row)
        handle = self._handle_hit(col, row)
        self.box_select.emit(self._classify(col, row) != "outside")
        if handle is not None:
            return
        voxel = self._voxel(pos)
        self.crosshair.emit(self.plane, *voxel)

    def _on_drag(self, start, pos, button: str = "left") -> None:
        if self._edit_tool != "box":
            if self._drag_start is None:
                self._drag_start = self._voxel(start)
                self._emit_tool(start, "start", button)
            self._emit_tool(pos, "move", button)
            return
        if button != "left":
            return
        if self._drag_start is None:
            start_voxel = self._voxel(start)
            down_col, down_row = self._pixel(start)
            self._emit_pick(down_col, down_row)
            hit = self._classify(down_col, down_row)
            offset = [0, 0, 0]
            if self._region is not None and hit not in ("inside", "outside"):
                for axis, letter in enumerate("ijk"):
                    for side in (0, 1):
                        if f"{letter}{side}" in hit:
                            offset[axis] = getattr(self._region, f"{letter}{side}") - start_voxel[axis]
            self._drag_offset = tuple(offset)
            self._drag_start = tuple(start_voxel[a] + offset[a] for a in range(3))
            self.box_anchor.emit(self.plane, self._drag_start, hit)
        self.box_dragged.emit(self.plane, self._drag_start, self._drag_voxel(pos), False)

    def _on_finish(self, start, pos, button: str = "left") -> None:
        if self._edit_tool != "box":
            self._drag_start = None
            self._emit_tool(pos, "finish", button)
            return
        if button != "left":
            self._drag_start = None
            return
        start_voxel = self._drag_start or self._voxel(start)
        end_voxel = self._drag_voxel(pos)
        moved = start_voxel != end_voxel
        self._drag_start = None
        self._drag_offset = (0, 0, 0)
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
