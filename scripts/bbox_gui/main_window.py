#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""病灶框选主窗口。只保留阅片、拉框、41% SUVmax 和保存。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QSlider,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from edit_tools import SliceEditor
from geometry import Box, map_index
from logging_setup import get_logger, log_file
from segment import FRACTION, SegmentResult, segment_from_seed, segment_suv41, self_check
from storage import (
    allocate_lesion_id, owns_lock, remember_lesion_ids,
    acquire_lock,
    has_saved_mask,
    lesion_from_box,
    list_patients,
    load_annotations,
    release_lock,
    save_annotations,
    write_lock,
)
from viewer import PlaneView, slice_marks, slice_rgb
from volume import StudyVolume, load_study

_LOG = get_logger("bbox_gui.ui")
VERSION = "1.1.3"

_STYLE = """
QWidget {
    background: #151b23; color: #dce3eb;
    font-family: "Noto Sans CJK SC", "Microsoft YaHei UI", "PingFang SC", sans-serif;
    font-size: 12px;
}
QWidget#patientPanel, QWidget#controlPanel { background: #19212b; }
QLabel { background: transparent; }
QLabel#panelTitle { color: #f0f4f8; font-size: 14px; font-weight: 600; padding: 2px 0 6px 0; }
QLabel#boxInfo { background: #1c2632; color: #bacbdb; border: 1px solid #2a3949; border-radius: 5px; padding: 7px 10px; }
QLabel#helpHint { color: #8998a9; padding: 6px 10px; font-size: 11px; }
QLabel#toolHint { color: #96a6b8; font-size: 11px; }
QGroupBox { background: #1c2530; border: 1px solid #2c3949; border-radius: 7px; margin-top: 10px; padding: 8px 6px 6px 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 11px; padding: 0 5px; color: #bdcddd; font-weight: 600; }
QTreeWidget, QTableWidget, QPlainTextEdit { background: #151d27; alternate-background-color: #19232e; border: 1px solid #2c3949; border-radius: 5px; selection-background-color: #294761; selection-color: #f0f6fc; outline: none; }
QTreeWidget::item { min-height: 33px; padding: 1px 5px; border: 0; }
QTreeWidget::item:hover, QTableWidget::item:hover { background: #223348; }
QTreeWidget::item:selected, QTableWidget::item:selected { background: #294761; color: #f0f6fc; }
QTableWidget { gridline-color: #243141; font-size: 11px; }
QTableWidget::item { padding: 3px; }
QHeaderView::section { background: #202c39; color: #9eb0c3; padding: 7px 5px; border: 0; border-bottom: 1px solid #304154; font-weight: 500; font-size: 11px; }
QTableCornerButton::section { background: #202c39; border: 0; }
QPushButton { background: #273546; color: #d6e1eb; border: 1px solid #384b60; border-radius: 5px; min-height: 25px; padding: 2px 8px; }
QPushButton:hover { background: #31465c; border-color: #607e9c; }
QPushButton:pressed { background: #1f3043; }
QPushButton:checked { background: #2c4e69; border: 1px solid #7799b8; color: #f2f7fb; }
QPushButton:disabled { background: #202a35; color: #627184; border-color: #2b3847; }
QPushButton#saveButton { background: #3c6686; border-color: #628ba9; color: #ffffff; font-weight: 600; }
QPushButton#saveButton:hover { background: #4b7b9d; }
QPushButton#saveButton:pressed { background: #315671; }
QPushButton#saveButton:disabled { background: #243544; color: #6d8193; border-color: #33485b; }
QPushButton[danger="true"] { color: #d3a3a8; background: #302a33; border-color: #50404b; }
QPushButton[danger="true"]:hover { color: #f2c2c5; background: #50333f; border-color: #8d5d68; }
QPushButton[danger="true"]:disabled { color: #70626c; background: #252731; border-color: #323541; }
QComboBox, QDoubleSpinBox, QSpinBox { background: #131c26; color: #dce6ef; border: 1px solid #36495d; border-radius: 4px; padding: 1px 4px; min-height: 24px; selection-background-color: #3e6487; }
QDoubleSpinBox:focus, QSpinBox:focus { border-color: #81a5c6; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { width: 14px; border: 0; background: #273748; }
QDoubleSpinBox::up-arrow, QSpinBox::up-arrow { image: url("__ASSETS__/up.svg"); width: 10px; height: 10px; }
QDoubleSpinBox::down-arrow, QSpinBox::down-arrow { image: url("__ASSETS__/down.svg"); width: 10px; height: 10px; }
QScrollArea { border: 0; background: #19212b; }
QSlider { background: transparent; }
QSlider::groove:horizontal { height: 3px; background: #344352; border-radius: 1px; }
QSlider::sub-page:horizontal { background: #658aa9; border-radius: 1px; }
QSlider::handle:horizontal { width: 10px; margin: -4px 0; border-radius: 5px; background: #b4c9db; }
QSlider::handle:horizontal:hover { background: #e0edf6; }
QRadioButton, QCheckBox { background: transparent; spacing: 5px; color: #b8c7d7; min-height: 23px; }
QRadioButton:checked, QCheckBox:checked { color: #f0f5fa; }
QRadioButton::indicator { width: 12px; height: 12px; border-radius: 7px; border: 1px solid #71869d; background: #17212c; }
QRadioButton::indicator:checked { border: 3px solid #8baeca; background: #3e607c; width: 8px; height: 8px; }
QCheckBox::indicator { width: 12px; height: 12px; border: 1px solid #71869d; border-radius: 3px; background: #17212c; }
QCheckBox::indicator:checked { image: url("__ASSETS__/check.svg"); background: #8baeca; border-color: #a7c0d5; }
QSplitter::handle { background: #10171f; width: 5px; }
QSplitter::handle:hover { background: #3a536b; }
QStatusBar { background: #10171f; color: #8fa2b6; border-top: 1px solid #2a3745; padding: 3px 5px; font-size: 11px; }
QStatusBar::item { border: 0; }
QMenuBar { background: #19212b; color: #acbbca; padding: 3px; border-bottom: 1px solid #2b3847; }
QMenuBar::item { padding: 4px 10px; background: transparent; }
QMenuBar::item:selected { background: #2a4056; color: #f1f5fa; border-radius: 3px; }
QMenu { background: #202c39; border: 1px solid #42566c; padding: 5px; }
QMenu::item { padding: 7px 24px 7px 14px; }
QMenu::item:selected { background: #34516c; }
QMenu::separator { height: 1px; background: #3b4c5e; margin: 5px; }
QScrollBar:vertical { width: 8px; background: #151d27; margin: 0; }
QScrollBar::handle:vertical { background: #42566b; border-radius: 3px; min-height: 28px; }
QScrollBar:horizontal { height: 8px; background: #151d27; margin: 0; }
QScrollBar::handle:horizontal { background: #42566b; border-radius: 3px; min-width: 28px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
QToolTip { background: #263748; color: #e2ebf3; border: 1px solid #58728b; padding: 6px; }
"""


class _LoadWorker(QThread):
    failed = Signal(str)
    loaded = Signal()

    def __init__(self, folder: Path) -> None:
        super().__init__()
        self.folder = Path(folder)
        self.study: StudyVolume | None = None

    def run(self) -> None:
        try:
            self.study = load_study(self.folder)
            self.loaded.emit()
        except Exception as exc:
            _LOG.exception("读取患者失败：%s", self.folder)
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self, data_root: Path, *, debug: bool = False) -> None:
        super().__init__()
        self.setWindowTitle(f"病灶框选 {VERSION}")
        self.resize(1500, 900)
        self.setStyleSheet(_STYLE.replace("__ASSETS__", (Path(__file__).resolve().parent / "assets").as_posix()))
        self.data_root = Path(data_root)
        self.debug = debug
        self.study: StudyVolume | None = None
        self.lesions: list = []
        self._box: Box | None = None
        self._box_selected = False
        self._box_mode = "draw"
        self._box_commit: str | None = None
        self._move_base: Box | None = None
        self._resize_edge = ""
        self._selected: int | None = None
        self._dirty = False
        self._pending_folder = None
        self._annotation_error = None
        self._gesture_reset: bool | None = None
        self._ijk = (0, 0, 0)
        self._fit_needed = False
        self._worker: _LoadWorker | None = None
        self._progress: QProgressDialog | None = None
        self._mode = "fusion"
        self.editor = SliceEditor()
        self._last_plane = "axial"
        self._build_ui()
        self._build_menu()
        self._slice_timer = QTimer(self)
        self._slice_timer.setSingleShot(True)
        self._slice_timer.setInterval(16)
        self._slice_plane: str | None = None
        self._slice_timer.timeout.connect(self._flush_slice)
        self._restore_settings()
        self.reload_patients()
        if self.debug:
            self.act_debug.setChecked(True)
            self._debug_box.show()

    def _build_ui(self) -> None:
        self.browser = QTreeWidget()
        self.browser.setHeaderLabels(["患者 / 检查", "状态"])
        self.browser.setColumnWidth(0, 145)
        self.browser.setRootIsDecorated(False)
        self.browser.setAlternatingRowColors(True)
        self.browser.header().setStretchLastSection(False)
        self.browser.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.browser.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.browser.setSortingEnabled(False)
        self.browser.header().setSectionsClickable(False)
        self.browser.itemSelectionChanged.connect(self._on_patient_selected)
        left = QWidget()
        left.setObjectName("patientPanel")
        left.setMinimumWidth(210)
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(10, 12, 10, 10)
        title = QLabel("病例列表")
        title.setObjectName("panelTitle")
        left_l.addWidget(title)
        left_l.addWidget(self.browser, 1)

        self.axial = PlaneView("axial", "轴位", "R", "L")
        self.coronal = PlaneView("coronal", "冠状位", "R", "L")
        self.sagittal = PlaneView("sagittal", "矢状位", "P", "A")
        self.views = (self.axial, self.coronal, self.sagittal)
        for view in self.views:
            view.slice_changed.connect(self._on_slice)
            view.crosshair.connect(self._on_crosshair)
            view.box_dragged.connect(self._on_box_drag)
            view.box_anchor.connect(self._on_box_anchor)
            view.box_select.connect(self._on_box_select)
            view.box_picked.connect(self._on_box_picked)
            view.seed_clicked.connect(self._on_seed)
            view.tool_event.connect(self._on_tool_event)
            view.undo_requested.connect(self._undo_edit)
        views = QWidget()
        views_l = QHBoxLayout(views)
        views_l.setContentsMargins(0, 0, 0, 0)
        views_l.setSpacing(5)
        for view in self.views:
            views_l.addWidget(view, 1)
        self.box_info = QLabel("当前框：无")
        self.box_info.setObjectName("boxInfo")
        center = QWidget()
        center_l = QVBoxLayout(center)
        center_l.setContentsMargins(5, 8, 5, 0)
        center_l.setSpacing(7)
        center_l.addWidget(views, 1)
        center_l.addWidget(self.box_info)

        self._hint = QLabel(
            "空白处拖出矩形并松开：新建病灶。点中已有框后，拖内部移动、拖边缘改大小，松开即更新这一个。"
            "不用点新建或更新。双击列表回到该病灶。"
        )
        self._hint.setWordWrap(True)
        self._hint.setObjectName("helpHint")

        right = QWidget()
        right.setObjectName("controlPanel")
        right.setMinimumWidth(310)
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(9, 3, 9, 5)
        right_l.setSpacing(5)
        right_l.addWidget(self._display_box())
        right_l.addWidget(self._window_box())
        right_l.addWidget(self._action_box())
        right_l.addWidget(self._edit_box())
        right_l.addWidget(self._lesion_box(), 1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setMinimumWidth(326)
        right_scroll.setWidget(right)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(center)
        split.addWidget(right_scroll)
        split.setStretchFactor(1, 1)
        split.setChildrenCollapsible(False)
        split.setSizes([225, 955, 320])
        wrap = QWidget()
        wrap_l = QVBoxLayout(wrap)
        wrap_l.setContentsMargins(0, 0, 0, 0)
        wrap_l.addWidget(split, 1)
        wrap_l.addWidget(self._hint)
        self.setCentralWidget(wrap)
        self.setStatusBar(QStatusBar())
        self._debug_box = QPlainTextEdit()
        self._debug_box.setReadOnly(True)
        self._debug_box.setMaximumHeight(140)
        self._debug_box.hide()
        wrap_l.addWidget(self._debug_box)

    def _tight(self, layout) -> None:
        layout.setContentsMargins(8, 7, 8, 6)
        layout.setSpacing(5)

    def _display_box(self) -> QGroupBox:
        box = QGroupBox("显示")
        form = QFormLayout(box)
        self._tight(form)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.mode_group = QButtonGroup(self)
        self._mode_buttons = {}
        for text, key in (("CT", "ct"), ("PET", "pet"), ("融合", "fusion")):
            button = QRadioButton(text)
            self.mode_group.addButton(button)
            self._mode_buttons[key] = button
            row.addWidget(button)
            button.toggled.connect(lambda on, name=key: on and self._set_mode(name))
        self._mode_buttons["fusion"].setChecked(True)
        form.addRow("图像", row)
        overlays = QHBoxLayout()
        overlays.setSpacing(12)
        self.chk_pet_gray = QCheckBox("灰度")
        self.chk_pet_gray.setToolTip("PET 用灰度显示，仍按 SUV 最小和最大映射。融合时 PET 那一层也是灰度。")
        self.chk_pet_gray.toggled.connect(lambda *_: self._refresh())
        overlays.addWidget(self.chk_pet_gray)
        self.chk_cross = QCheckBox("十字")
        self.chk_cross.setChecked(True)
        self.chk_cross.toggled.connect(lambda *_: self._refresh(images=set()))
        overlays.addWidget(self.chk_cross)
        overlays.addStretch(1)
        form.addRow("叠加", overlays)
        self.fusion = QSlider(Qt.Orientation.Horizontal)
        self.fusion.setRange(0, 100)
        self.fusion.setValue(45)
        self.fusion.setMaximumHeight(16)
        self.fusion.valueChanged.connect(lambda *_: self._refresh())
        form.addRow("融合", self.fusion)
        self.zoom = QSlider(Qt.Orientation.Horizontal)
        self.zoom.setRange(50, 400)
        self.zoom.setValue(100)
        self.zoom.setMaximumHeight(16)
        self.zoom.valueChanged.connect(self._on_zoom)
        form.addRow("缩放", self.zoom)
        self.wheel = QSpinBox()
        self.wheel.setRange(1, 10)
        self.wheel.setValue(1)
        self.wheel.setMaximumWidth(56)
        self.wheel.setToolTip("滚轮每格翻动的层数。1 表示一格一层。")
        self.wheel.valueChanged.connect(self._on_wheel)
        form.addRow("滚轮层数", self.wheel)
        return box

    def _window_box(self) -> QGroupBox:
        box = QGroupBox("窗宽窗位 / SUV")
        layout = QGridLayout(box)
        self._tight(layout)
        presets = (("软组织", 40, 400), ("肺窗", -600, 1500), ("骨窗", 300, 1500))
        for col, (text, wl, ww) in enumerate(presets):
            button = QPushButton(text)
            button.setToolTip(f"WL {wl}，WW {ww}")
            button.clicked.connect(lambda *_a, a=wl, b=ww: self._set_window(a, b))
            layout.addWidget(button, 0, col)
        self.wl = QDoubleSpinBox()
        self.ww = QDoubleSpinBox()
        self.wl.setRange(-2000, 3000)
        self.ww.setRange(1, 4000)
        self.wl.setDecimals(0)
        self.ww.setDecimals(0)
        self.wl.setValue(40)
        self.ww.setValue(400)
        self.wl.setMaximumWidth(72)
        self.ww.setMaximumWidth(72)
        self.wl.valueChanged.connect(lambda *_: self._refresh())
        self.ww.valueChanged.connect(lambda *_: self._refresh())
        wl_row = QHBoxLayout()
        wl_row.setSpacing(3)
        wl_row.addWidget(QLabel("WL"))
        wl_row.addWidget(self.wl)
        wl_row.addWidget(QLabel("WW"))
        wl_row.addWidget(self.ww)
        layout.addLayout(wl_row, 1, 0, 1, 3)
        self.suv_min = QDoubleSpinBox()
        self.suv_max = QDoubleSpinBox()
        for spin, value, lo, hi in (
            (self.suv_min, 0.0, -5.0, 50.0),
            (self.suv_max, 6.0, 0.1, 200.0),
        ):
            spin.setRange(lo, hi)
            spin.setDecimals(1)
            spin.setValue(value)
            spin.setMaximumWidth(64)
            spin.valueChanged.connect(self._on_suv_range)
        suv_row = QHBoxLayout()
        suv_row.setSpacing(3)
        suv_row.addWidget(QLabel("SUV"))
        suv_row.addWidget(self.suv_min)
        suv_row.addWidget(QLabel("–"))
        suv_row.addWidget(self.suv_max)
        layout.addLayout(suv_row, 2, 0, 1, 3)
        return box

    def _on_suv_range(self, *_):
        if self.suv_min.value() >= self.suv_max.value():
            self.suv_min.blockSignals(True)
            self.suv_min.setValue(self.suv_max.value() - 0.1)
            self.suv_min.blockSignals(False)
        self._refresh()

    def _action_box(self) -> QGroupBox:
        box = QGroupBox("病灶操作")
        layout = QGridLayout(box)
        self._tight(layout)
        self.btn_seed = QPushButton("点选")
        self.btn_delete = QPushButton("删除")
        self.btn_clear = QPushButton("取消选框")
        self.btn_save = QPushButton("保存")
        self.btn_save.setObjectName("saveButton")
        self.btn_delete.setProperty("danger", True)
        self.btn_seed.setCheckable(True)
        self.btn_seed.setToolTip("打开后，在病灶上单击。以该点为种子向外找边界，再按边界内 41% SUVmax 生成 ROI 和边界框。")
        self.btn_delete.setToolTip("删除选中病灶，其他编号不变")
        self.btn_clear.setToolTip("只去掉画面上的框，不删除已有病灶")
        self.btn_seed.toggled.connect(self._on_seed_mode)
        self.btn_delete.clicked.connect(self._delete_lesion)
        self.btn_clear.clicked.connect(self._clear_box)
        self.btn_save.clicked.connect(self._save)
        layout.addWidget(self.btn_seed, 0, 0)
        layout.addWidget(self.btn_clear, 0, 1)
        layout.addWidget(self.btn_delete, 1, 0)
        layout.addWidget(self.btn_save, 1, 1)
        return box

    def _edit_box(self) -> QGroupBox:
        box = QGroupBox("改边缘")
        layout = QGridLayout(box)
        self._tight(layout)
        self.tool_hint = QLabel("先选中表格里的病灶。")
        self.tool_hint.setWordWrap(True)
        self.tool_hint.setObjectName("toolHint")
        layout.addWidget(self.tool_hint, 0, 0, 1, 4)
        layout.addWidget(QLabel("半径(体素)"), 1, 0)
        self.spin_brush = QSpinBox()
        self.spin_brush.setRange(3, 15)
        self.spin_brush.setValue(5)
        self.spin_brush.setMaximumWidth(56)
        layout.addWidget(self.spin_brush, 1, 1)
        self.btn_brush = self._tool_button("笔刷", self._on_brush)
        self.btn_pen = self._tool_button("画笔", self._on_pen)
        self.btn_poly = self._tool_button("多边形", self._on_polygon)
        self.btn_undo = QPushButton("撤销")
        self.btn_undo.setToolTip("撤销上一步勾画、新建、更新或删除")
        self.btn_undo.clicked.connect(self._undo_edit)
        layout.addWidget(self.btn_brush, 2, 0)
        layout.addWidget(self.btn_pen, 2, 1)
        layout.addWidget(self.btn_poly, 2, 2)
        layout.addWidget(self.btn_undo, 2, 3)
        return box

    def _tool_button(self, text: str, slot) -> QPushButton:
        button = QPushButton(text)
        button.setCheckable(True)
        button.toggled.connect(slot)
        return button

    def _checked_tool_style(self, on: bool) -> str:
        if not on:
            return ""
        return "QPushButton { border: 1px solid #7799b8; background: #2c4e69; color: #f2f7fb; }"

    def _lesion_box(self) -> QGroupBox:
        box = QGroupBox("病灶")
        layout = QVBoxLayout(box)
        self.btn_outline = QPushButton("全部边缘")
        self.btn_outline.setCheckable(True)
        self.btn_outline.setToolTip("在轴位、冠状位和矢状位画出每个病灶的 41% SUVmax 边缘，并标上编号。再按一次关闭。")
        self.btn_outline.toggled.connect(self._on_outline)
        layout.addWidget(self.btn_outline)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["编号", "CT 的 k", "SUVmax", "体素", "操作"])
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setColumnWidth(4, 52)
        self.table.setMinimumHeight(140)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(34)
        for column in range(4):
            self.table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(False)
        self.table.horizontalHeader().setSectionsClickable(False)
        self.table.itemSelectionChanged.connect(self._on_lesion_row)
        self.table.itemDoubleClicked.connect(lambda item: self._focus_lesion(item.row()))
        layout.addWidget(self.table)
        return box

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("文件")
        open_dir = QAction("打开数据目录…", self)
        open_dir.triggered.connect(self._choose_root)
        save = QAction("保存", self)
        save.setShortcut(QKeySequence.StandardKey.Save)
        save.triggered.connect(self._save)
        file_menu.addAction(open_dir)
        file_menu.addAction(save)
        file_menu.addSeparator()
        quit_act = QAction("退出", self)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        debug_menu = self.menuBar().addMenu("调试")
        self.act_debug = QAction("调试模式", self)
        self.act_debug.setCheckable(True)
        self.act_debug.toggled.connect(self._set_debug)
        check = QAction("运行分割自检", self)
        check.triggered.connect(self._run_self_check)
        show_log = QAction("打开日志文件位置", self)
        show_log.triggered.connect(self._show_log)
        debug_menu.addAction(self.act_debug)
        debug_menu.addAction(check)
        debug_menu.addAction(show_log)

        help_menu = self.menuBar().addMenu("帮助")
        about = QAction("关于本软件", self)
        about.triggered.connect(self._about)
        help_menu.addAction(about)

    def reload_patients(self) -> None:
        chosen = None
        current = self.browser.currentItem()
        if current is not None:
            chosen = current.data(0, Qt.ItemDataRole.UserRole)
        self.browser.blockSignals(True)
        self.browser.clear()
        for folder in list_patients(self.data_root):
            patient_id, study_date = _split_name(folder)
            label = f"{patient_id}  {study_date}".strip()
            item = QTreeWidgetItem([label, "已保存" if has_saved_mask(folder) else "未勾画"])
            item.setData(0, Qt.ItemDataRole.UserRole, str(folder))
            self.browser.addTopLevelItem(item)
            if chosen and str(folder) == chosen:
                self.browser.setCurrentItem(item)
        self.browser.blockSignals(False)
        self.statusBar().showMessage(f"{self.data_root}  ·  {self.browser.topLevelItemCount()} 名患者")

    def load_patient(self, folder: Path, *, sync: bool = False) -> bool:
        if self._worker is not None and self._worker.isRunning():
            return False
        if not self._resolve_dirty():
            return False
        folder = Path(folder)
        try:
            write_lock(folder)
        except Exception as exc:
            QMessageBox.warning(self, "患者无法编辑", str(exc))
            self._reselect_current()
            return False
        self._pending_folder = folder
        if sync:
            try:
                study = load_study(folder)
                return self._install_study(study)
            except Exception as exc:
                self._load_failed_cleanup()
                QMessageBox.warning(self, "无法读取", str(exc))
                return False
        self._begin_async_load(folder)
        return True

    def _load_failed_cleanup(self):
        if self._pending_folder is not None:
            if self.study is None or self.study.folder != self._pending_folder:
                release_lock(self._pending_folder)
        self._pending_folder = None
        self._reselect_current()

    def _begin_async_load(self, folder: Path) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.statusBar().showMessage("上一名患者还在读取，请稍候")
            return
        self.browser.setEnabled(False)
        self._progress = QProgressDialog(
            "正在读取原始 CT，并把 PET 线性插值到 CT 网格…", None, 0, 0, self
        )
        self._progress.setWindowTitle("读取")
        self._progress.setCancelButton(None)
        self._progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress.show()
        self._worker = _LoadWorker(folder)
        self._worker.loaded.connect(self._on_worker_ok)
        self._worker.failed.connect(self._on_worker_fail)
        self._worker.start()

    def _on_worker_ok(self) -> None:
        study = self._worker.study if self._worker is not None else None
        self._close_progress()
        if study is None:
            return
        self._install_study(study)

    def _on_worker_fail(self, message: str) -> None:
        self._close_progress()
        self._load_failed_cleanup()
        if self.study is None:
            self.browser.blockSignals(True)
            self.browser.clearSelection()
            self.browser.blockSignals(False)
        else:
            self._reselect_current()
        QMessageBox.warning(self, "无法读取", f"{message}\n\n详细原因已写入：\n{log_file()}")

    def _close_progress(self) -> None:
        self.browser.setEnabled(True)
        if self._progress is not None:
            self._progress.close()
            self._progress = None

    def _install_study(self, study: StudyVolume) -> None:
        try:
            write_lock(study.folder)
            lesions, mask, note = load_annotations(study)
        except Exception as exc:
            _LOG.exception("读取已有勾画失败：%s", study.folder)
            QMessageBox.warning(self, "已有勾画无法读取", f"{exc}\n\n日志：{log_file()}")
            self._annotation_error = study.folder
            self._load_failed_cleanup()
            if self.study is None or self.study.folder != study.folder:
                release_lock(study.folder)
            self.btn_save.setEnabled(self.study is not None and self.study.folder != study.folder)
            return False
        previous_study = self.study
        self._pending_folder = None
        self._annotation_error = None
        self.btn_save.setEnabled(True)
        study.mask = mask
        try:
            remember_lesion_ids(study, lesions)
        except Exception as exc:
            _LOG.exception("记录病灶历史编号失败：%s", study.folder)
            release_lock(study.folder)
            QMessageBox.warning(self, "无法记录病灶编号", str(exc))
            return False
        if previous_study is not None and previous_study.folder != study.folder:
            release_lock(previous_study.folder)
        self.study = study
        self.lesions = lesions
        self._box = lesions[0].box if lesions else None
        self._box_selected = self._box is not None
        self._selected = lesions[0].lesion_id if lesions else None
        self._set_dirty(False)
        self._gesture_reset = None
        self.editor.reset()
        self.btn_seed.setChecked(False)
        self._release_edit_buttons()
        self._ijk = tuple(int(n // 2) for n in study.ct.shape)
        if lesions:
            self._ijk = self._lesion_focus_ijk(lesions[0])
        self._fit_needed = True
        self.zoom.setValue(100)
        write_lock(study.folder)
        self._fill_table()
        self._refresh()
        text = f"已打开 {study.patient_id}  {study.study_date}  CT {study.shape_original}"
        if note:
            text += "  ·  " + note
        self.statusBar().showMessage(text)
        _LOG.info("%s  已有病灶 %d", text, len(lesions))
        return True

    def _on_patient_selected(self) -> None:
        item = self.browser.currentItem()
        if item is None:
            return
        folder = Path(item.data(0, Qt.ItemDataRole.UserRole))
        if self.study is not None and folder == self.study.folder:
            return
        if not self.load_patient(folder):
            self._reselect_current()

    def _reselect_current(self) -> None:
        if self.study is None:
            return
        self.browser.blockSignals(True)
        for row in range(self.browser.topLevelItemCount()):
            item = self.browser.topLevelItem(row)
            if item and item.data(0, Qt.ItemDataRole.UserRole) == str(self.study.folder):
                self.browser.setCurrentItem(item)
                break
        self.browser.blockSignals(False)

    def _style(self) -> dict:
        return {
            "mode": self._mode,
            "wl": float(self.wl.value()),
            "ww": float(self.ww.value()),
            "suv_min": float(self.suv_min.value()),
            "suv_max": max(float(self.suv_max.value()), float(self.suv_min.value()) + 0.1),
            "fusion": float(self.fusion.value()) / 100.0,
            "pet_gray": self.chk_pet_gray.isChecked(),
            "selected_label": int(self._selected or 0),
            "outline": self.btn_outline.isChecked(),
            "hide_label": self._hidden_label(),
        }

    def _refresh(self, images: set[str] | None = None) -> None:
        study = self.study
        if study is None:
            return
        i, j, k = self._ijk
        shape = study.ct.shape
        sx, sy, sz = study.spacing
        planes = (
            (self.axial, "axial", sx, sy, shape[2] - 1, f"轴位  {k + 1}/{shape[2]}"),
            (self.coronal, "coronal", sx, sz, shape[1] - 1, f"冠状位  {j + 1}/{shape[1]}"),
            (self.sagittal, "sagittal", sy, sz, shape[0] - 1, f"矢状位  {i + 1}/{shape[0]}"),
        )
        style = self._style() if images is None or images else None
        show_cross = self.chk_cross.isChecked()
        for view, plane, col_mm, row_mm, maximum, title in planes:
            view._shape = shape
            view._index = (i, j, k)
            if images is None or plane in images:
                rgb = slice_rgb(study.ct, study.pet, study.mask, plane, i, j, k, **style)
                view.set_image(rgb, shape, (i, j, k), col_mm, row_mm, maximum, title)
                if self._fit_needed:
                    view.box.autoRange()
                    view.fit_range = view.box.viewRange()
            view.set_crosshair_visible(show_cross)
            view.show_crosshair(i, j, k)
            draft = self._box_commit == "new"
            active_id = None if draft or self._selected is None else self._selected
            view.show_boxes(
                [(lesion.lesion_id, lesion.box) for lesion in self.lesions],
                self._box, active_id, self._box_selected, i, j, k,
            )
            if self.btn_outline.isChecked():
                view.show_marks(slice_marks(
                    study.mask, plane, i, j, k, int(self._selected or 0),
                ))
            else:
                view.show_marks([])
            self._show_edit_overlay(view, plane)
        self._fit_needed = False
        if images is None:
            self._update_box_info()
        self._update_status()

    def _update_box_info(self, *, with_suv: bool = True) -> None:
        if self.study is None or self._box is None:
            self.box_info.setText("当前框：无")
            return
        region = self._box.normalized()
        sx, sy, sz = self.study.spacing
        ni = region.i1 - region.i0 + 1
        nj = region.j1 - region.j0 + 1
        nk = region.k1 - region.k0 + 1
        state = "已选中" if self._box_selected else "未选中"
        text = (
            f"当前框（{state}）  左右 {ni * sx:.1f} mm"
            f"    前后 {nj * sy:.1f} mm    上下 {nk * sz:.1f} mm"
            f"    体素 {ni}×{nj}×{nk}"
        )
        voxels = (region.i1 - region.i0 + 1) * (region.j1 - region.j0 + 1) * (region.k1 - region.k0 + 1)
        if with_suv and voxels <= 250_000:
            sub = self.study.pet[region.i0:region.i1 + 1, region.j0:region.j1 + 1, region.k0:region.k1 + 1]
            finite = sub[np.isfinite(sub)]
            suv_max = float(finite.max()) if finite.size else 0.0
            text += f"    SUVmax {suv_max:.2f}    41% {FRACTION * max(suv_max, 0):.2f}"
        self.box_info.setText(text)

    def _update_status(self) -> None:
        study = self.study
        if study is None:
            return
        i, j, k = self._ijk
        ci, cj, ck = map_index((i, j, k), study.ct.shape, study.ornt_can_to_orig)
        hu = float(study.ct[i, j, k])
        suv = float(study.pet[i, j, k])
        text = (
            f"{study.patient_id}  {study.study_date}   "
            f"CT体素 ({ci}, {cj}, {ck})   HU {hu:.0f}   SUV {suv:.2f}"
        )
        if self.debug:
            text += f"   显示网格 ({i}, {j}, {k})"
        if self._dirty:
            text += "   ·  边界框或 mask 已修改，尚未保存"
        self.statusBar().showMessage(text)

    def _on_slice(self, plane: str, index: int) -> None:
        self._finish_active_stroke()
        self._last_plane = plane
        i, j, k = self._ijk
        if plane == "axial":
            k = index
        elif plane == "coronal":
            j = index
        else:
            i = index
        self._ijk = (i, j, k)
        self._drop_edit_if_slice_moved()
        self._slice_plane = plane
        self._slice_timer.start()

    def _flush_slice(self) -> None:
        plane = self._slice_plane
        if plane:
            self._refresh(images={plane})

    def _on_crosshair(self, _plane: str, i: int, j: int, k: int) -> None:
        self._finish_active_stroke()
        old = self._ijk
        self._ijk = (i, j, k)
        self._drop_edit_if_slice_moved()
        changed = set()
        if old[2] != k:
            changed.add("axial")
        if old[1] != j:
            changed.add("coronal")
        if old[0] != i:
            changed.add("sagittal")
        self._refresh(images=changed)

    def _clip_box(self, box: Box) -> Box:
        if self.study is None:
            return box.normalized()
        nx, ny, nz = self.study.ct.shape

        def shift(a0: int, a1: int, limit: int) -> tuple[int, int]:
            if a0 < 0:
                a1 -= a0
                a0 = 0
            if a1 > limit - 1:
                a0 -= a1 - (limit - 1)
                a1 = limit - 1
            return max(0, a0), min(limit - 1, a1)

        region = box.normalized()
        i0, i1 = shift(region.i0, region.i1, nx)
        j0, j1 = shift(region.j0, region.j1, ny)
        k0, k1 = shift(region.k0, region.k1, nz)
        return Box(i0, i1, j0, j1, k0, k1)

    def _on_box_picked(self, lesion_id: int) -> None:
        lesion = next((item for item in self.lesions if item.lesion_id == int(lesion_id)), None)
        if lesion is None:
            return
        if self._selected != lesion.lesion_id:
            self._finish_active_stroke()
            self.editor.clear_pen()
            self.editor.clear_polygon()
            self.editor.tool = "box"
            self._release_edit_buttons()
        self._selected = lesion.lesion_id
        if self._box_commit != "new":
            self._box = lesion.box
        self._box_selected = True
        self._fill_table()
        self._update_box_info(with_suv=False)

    def _on_box_select(self, selected: bool) -> None:
        if self._box is None:
            self._box_selected = False
        else:
            self._box_selected = bool(selected)
        self._refresh(images=set())
        self._update_box_info(with_suv=False)

    def _on_box_anchor(self, _plane: str, _start: tuple, hit: str) -> None:
        self._move_base = self._box.normalized() if self._box is not None else None
        self._resize_edge = ""
        grabbed = self._box_selected and self._move_base is not None and hit != "outside"
        if grabbed:
            if hit == "inside":
                self._box_mode = "move"
            else:
                self._box_mode = "resize"
                self._resize_edge = hit
            self._box_commit = "update" if self._selected is not None else "new"
            return
        # 从空白处拉框一律新建。改已有病灶必须抓住它的内部或边缘。
        self._box_mode = "draw"
        self._gesture_reset = True
        self._box_commit = "new"

    def _on_box_drag(self, plane: str, start: tuple, end: tuple, finished: bool) -> None:
        if self._box_mode == "move" and self._move_base is not None:
            self._box = self._clip_box(self._move_base.translated(plane, start, end))
        elif self._box_mode == "resize" and self._move_base is not None:
            self._box = self._clip_box(self._move_base.resized(self._resize_edge, end))
        else:
            if self._gesture_reset is None:
                self._gesture_reset = self._box is None
            current = self._box or Box(start[0], start[0], start[1], start[1], start[2], start[2])
            self._box = current.apply_drag(plane, start, end, reset_fixed=self._gesture_reset)
        if finished:
            commit = self._box_commit
            self._box_commit = None
            self._gesture_reset = None
            self._box_mode = "draw"
            self._box_selected = self._box is not None
            _LOG.debug("框 %s %s -> %s", plane, start, self._box)
            if commit == "new":
                self._commit_box(None)
                return
            if commit == "update" and self._selected is not None:
                self._commit_box(self._selected)
                return
        self._refresh(images=set())
        self._update_box_info(with_suv=finished)

    def _hidden_label(self) -> int:
        if self.editor.tool == "polygon" and self.editor.poly_paths:
            return int(self.editor.poly_label)
        return 0

    def _show_edit_overlay(self, view, plane: str) -> None:
        if self.editor.tool == "pen" and self.editor.pen_plane == plane and self.editor.pen_points:
            view.show_pen(self.editor.pen_points)
        else:
            view.show_pen([])
        if self.editor.tool == "polygon" and self.editor.poly_plane == plane and self.editor.poly_paths:
            view.show_polygon(self.editor.poly_paths)
        else:
            view.show_polygon([])

    def _on_brush(self, on: bool) -> None:
        self._choose_tool("brush", on)

    def _on_pen(self, on: bool) -> None:
        self._choose_tool("pen", on)

    def _on_polygon(self, on: bool) -> None:
        self._choose_tool("polygon", on)

    def _choose_tool(self, tool: str, on: bool) -> None:
        self._finish_active_stroke()
        buttons = {"brush": self.btn_brush, "pen": self.btn_pen, "polygon": self.btn_poly}
        if on and self.btn_seed.isChecked():
            self.btn_seed.setChecked(False)
        if on and (self.study is None or not self._selected):
            buttons[tool].blockSignals(True)
            buttons[tool].setChecked(False)
            buttons[tool].blockSignals(False)
            self.statusBar().showMessage("请先在表格中选中要修改的病灶")
            return
        if on:
            for name, button in buttons.items():
                if name != tool and button.isChecked():
                    button.blockSignals(True)
                    button.setChecked(False)
                    button.blockSignals(False)
            self.editor.tool = tool
            self.editor.clear_pen()
            if tool != "polygon":
                self.editor.clear_polygon()
            if tool == "polygon" and not self.editor.load_polygon(
                self.study, self._active_plane(), self._ijk, int(self._selected or 0)
            ):
                self.editor.tool = "box"
                buttons[tool].blockSignals(True)
                buttons[tool].setChecked(False)
                buttons[tool].blockSignals(False)
                self.statusBar().showMessage("当前层没有这个病灶，不能转成多边形")
        elif self.editor.tool == tool:
            self.editor.tool = "box"
            self.editor.clear_pen()
            self.editor.clear_polygon()
        for button in buttons.values():
            button.setStyleSheet(self._checked_tool_style(button.isChecked()))
        for view in self.views:
            view.set_edit_tool(self.editor.tool)
        self._update_tool_hint()
        self._refresh()

    def _active_plane(self) -> str:
        return self._last_plane

    def _update_tool_hint(self) -> None:
        hints = {
            "box": "空白处松开即新建。抓住框的内部或边缘再松开，才更新这一个。",
            "brush": "笔刷：左键涂当前病灶，右键擦除。只改当前这一层。",
            "pen": "画笔：拖动松开后封闭并加入当前病灶。连续单击须点中绿色空心方块。按住 Shift 去掉这块。右键撤销。",
            "polygon": "多边形：拖拽空心方块修改当前层边界，内部不铺颜色。右键撤销。换层后退出。",
        }
        self.tool_hint.setText(hints.get(self.editor.tool, hints["box"]))

    def _drop_edit_if_slice_moved(self) -> None:
        if self.editor.pen_points and not self.editor.same_pen_slice(self._ijk):
            self.editor.clear_pen()
        if self.editor.poly_paths and not self.editor.same_poly_slice(self._ijk):
            self.editor.clear_polygon()
            if self.btn_poly.isChecked():
                self.btn_poly.blockSignals(True)
                self.btn_poly.setChecked(False)
                self.btn_poly.blockSignals(False)
                self.editor.tool = "box"
                self.btn_poly.setStyleSheet("")
                for view in self.views:
                    view.set_edit_tool("box")
                self._update_tool_hint()

    def _on_tool_event(self, plane: str, col: float, row: float, phase: str, button: str) -> None:
        if self.study is None or self.editor.tool == "box":
            return
        shift = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
        host = {"axial": self.axial, "coronal": self.coronal, "sagittal": self.sagittal}[plane]
        result = self.editor.handle(
            self.study, self.lesions, self._selected, self._ijk, plane, col, row, phase, button,
            radius=int(self.spin_brush.value()), subtract=shift, pen_tolerance=host.pen_tolerance(),
        )
        self._apply_edit(result)

    def _finish_active_stroke(self):
        if self.study is not None and self.editor._stroke:
            self._apply_edit(self.editor._finish_brush(self.study, self.lesions, self._selected))
        if self.study is not None and self.editor._poly_undo:
            self._apply_edit(self.editor.finish_polygon(self.study, self.lesions, self._selected))

    def _undo_edit(self) -> None:
        if self.study is None:
            return
        result = self.editor.undo(self.study, self.lesions, self._selected)
        if self.editor.tool == "polygon" and not self.editor.load_polygon(
            self.study, self.editor.poly_plane or self._active_plane(), self._ijk, int(result.selected or 0)
        ):
            self.btn_poly.blockSignals(True)
            self.btn_poly.setChecked(False)
            self.btn_poly.blockSignals(False)
            self.editor.tool = "box"
            for view in self.views:
                view.set_edit_tool("box")
            self._update_tool_hint()
        self._apply_edit(result)

    def _apply_edit(self, result) -> None:
        self.lesions = result.lesions
        self._selected = result.selected
        selected = next((item for item in self.lesions if item.lesion_id == self._selected), None)
        self._box = selected.box if selected else None
        self._box_selected = selected is not None
        if result.dirty:
            self._set_dirty(True)
            self._ensure_outline()
        if result.message:
            self.statusBar().showMessage(result.message)
        self._fill_table()
        self._refresh()

    def _clear_box(self) -> None:
        self._box = None
        self._box_selected = False
        self._gesture_reset = None
        self._refresh()

    def _new_lesion(self) -> None:
        self._commit_box(None)

    def _update_lesion(self) -> None:
        if self._selected is None:
            QMessageBox.information(self, "更新病灶", "请先在下方表格里选中一个病灶。")
            return
        self._commit_box(self._selected)

    def _commit_box(self, replace_id: int | None, prepared: SegmentResult | None = None) -> None:
        if self.study is None or self._box is None:
            return
        previous = next((item for item in self.lesions if item.lesion_id == replace_id), None)
        if previous is not None and previous.method == "manual" and previous.voxel_count > 0:
            answer = QMessageBox.question(
                self, "重新计算病灶", "该病灶包含手工修改。调整框将按41% SUVmax重新分割，并替换手工mask。是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._box = previous.box
                self._refresh()
                return
        result = prepared if prepared is not None else segment_suv41(self.study.pet, self._box)
        if result.voxel_count <= 0:
            _LOG.warning("41%% 分割没有体素，患者 %s", self.study.patient_id)
            if replace_id is not None and int(np.count_nonzero(self.study.mask == int(replace_id))) > 0:
                self._retarget_box(int(replace_id))
                return
            self._add_manual_lesion(replace_id)
            return
        if np.any(result.component & (self.study.mask != 0) & (self.study.mask != int(replace_id or 0))):
            self.statusBar().showMessage("分割区域与其他病灶重叠，未修改。请缩小框或编辑原病灶。")
            return
        self.editor._push(self.study, self.lesions, self._selected)
        if replace_id is None:
            lesion_id = allocate_lesion_id(self.study, self.lesions)
        else:
            lesion_id = int(replace_id)
            self.study.mask[self.study.mask == lesion_id] = 0
        self.study.mask[result.component] = np.uint16(lesion_id)
        lesion = lesion_from_box(
            self.study, lesion_id, self._box, result.suv_max, result.threshold, result.voxel_count
        )
        self.lesions = [item for item in self.lesions if item.lesion_id != lesion_id]
        self.lesions.append(lesion)
        self.lesions.sort(key=lambda item: item.lesion_id)
        for item in self.lesions:
            item.voxel_count = int(np.count_nonzero(self.study.mask == item.lesion_id))
        self._selected = lesion_id
        self._box_selected = True
        # Every displayed plane must intersect the new/updated region.
        b = self._box.normalized()
        limits = ((b.i0,b.i1),(b.j0,b.j1),(b.k0,b.k1))
        self._ijk = tuple(int(np.clip(v, lo, hi)) for v,(lo,hi) in zip(self._ijk,limits))
        self._set_dirty(True)
        self._ensure_outline()
        self._fill_table()
        self._refresh()
        verb = "已新建" if replace_id is None else "已更新"
        self.statusBar().showMessage(
            f"{verb}病灶 {lesion_id}  体素 {lesion.voxel_count}  SUVmax {result.suv_max:.2f}  "
            f"阈值 {result.threshold:.2f}  ·  尚未保存"
        )

    def _manual_box_around(self, i: int, j: int, k: int) -> Box:
        sx, sy, sz = self.study.spacing if self.study is not None else (1.0, 1.0, 1.0)
        ni = max(2, int(round(10.0 / max(sx, 1e-3))))
        nj = max(2, int(round(10.0 / max(sy, 1e-3))))
        nk = max(1, int(round(10.0 / max(sz, 1e-3))))
        return self._clip_box(Box(i - ni, i + ni, j - nj, j + nj, k - nk, k + nk))

    def _add_manual_lesion(self, replace_id: int | None) -> None:
        self.editor._push(self.study, self.lesions, self._selected)
        if replace_id is None:
            lesion_id = allocate_lesion_id(self.study, self.lesions)
        else:
            lesion_id = int(replace_id)
        lesion = lesion_from_box(self.study, lesion_id, self._box, 0.0, 0.0, int(np.count_nonzero(self.study.mask == lesion_id)))
        lesion.method = "manual"
        self.lesions = [item for item in self.lesions if item.lesion_id != lesion_id]
        self.lesions.append(lesion)
        self.lesions.sort(key=lambda item: item.lesion_id)
        self._selected = lesion_id
        self._box_selected = True
        # Every displayed plane must intersect the new/updated region.
        b = self._box.normalized()
        limits = ((b.i0,b.i1),(b.j0,b.j1),(b.k0,b.k1))
        self._ijk = tuple(int(np.clip(v, lo, hi)) for v,(lo,hi) in zip(self._ijk,limits))
        self._set_dirty(True)
        self._ensure_outline()
        self._fill_table()
        self._refresh()
        where = "CT" if self._mode == "ct" else "CT 或融合图"
        self.statusBar().showMessage(
            f"病灶 {lesion_id} 摄取不足以生成 41% 轮廓。请切换到{where}，用笔刷或画笔勾画。尚未保存"
        )

    def _retarget_box(self, lesion_id: int) -> None:
        old = next(item for item in self.lesions if item.lesion_id == lesion_id)
        count = int(np.count_nonzero(self.study.mask == lesion_id))
        if count:
            self._box = old.box
            self.statusBar().showMessage("新框无法生成有效分割，已保留原病灶及框。")
            self._refresh()
            return
        self.editor._push(self.study, self.lesions, self._selected)
        lesion = lesion_from_box(self.study, lesion_id, self._box, old.suv_max, old.suv_threshold, count)
        self.lesions = [lesion if item.lesion_id == lesion_id else item for item in self.lesions]
        self._selected = lesion_id
        self._box_selected = True
        # Every displayed plane must intersect the new/updated region.
        b = self._box.normalized()
        limits = ((b.i0,b.i1),(b.j0,b.j1),(b.k0,b.k1))
        self._ijk = tuple(int(np.clip(v, lo, hi)) for v,(lo,hi) in zip(self._ijk,limits))
        self._set_dirty(True)
        self._fill_table()
        self._refresh()
        self.statusBar().showMessage("摄取不足以重算 41% 轮廓，已保留手画 mask，并更新了边界框。尚未保存")

    def _on_seed_mode(self, on: bool) -> None:
        if on:
            self._finish_active_stroke()
            self.editor.tool = "box"
            self.editor.clear_pen()
            self.editor.clear_polygon()
            self._release_edit_buttons()
        for view in self.views:
            view.set_seed_mode(on)
        self.btn_seed.setStyleSheet(self._checked_tool_style(on))
        if on:
            self.statusBar().showMessage("点选：在病灶上单击。计算仍用 PET，画面可以是 CT、PET 或融合。")

    def _on_seed(self, _plane: str, i: int, j: int, k: int) -> None:
        if self.study is None:
            return
        self._ijk = (i, j, k)
        box, result = segment_from_seed(self.study.pet, (i, j, k), self.study.spacing)
        if box is None:
            self._box = self._manual_box_around(i, j, k)
            self._box_selected = True
            self._add_manual_lesion(None)
            return
        self._box = box
        self._box_selected = True
        self._commit_box(None, prepared=result)

    def _set_dirty(self, on: bool) -> None:
        self._dirty = bool(on)
        star = " *" if self._dirty else ""
        self.setWindowTitle(f"病灶框选 {VERSION}{star}")

    def _ensure_outline(self) -> None:
        if not self.lesions or self.btn_outline.isChecked():
            return
        self.btn_outline.blockSignals(True)
        self.btn_outline.setChecked(True)
        self.btn_outline.blockSignals(False)
        self.btn_outline.setStyleSheet(
            "QPushButton { border: 1px solid #7799b8; background: #2c4e69; color: #f2f7fb; }"
        )

    def _delete_lesion(self) -> None:
        if self._selected is None:
            return
        self._delete_one(self._selected)

    def _delete_one(self, lesion_id: int) -> None:
        if self.study is None:
            return
        answer = QMessageBox.question(
            self, "删除病灶", f"删除病灶 {lesion_id} 的 ROI 和边界框？其他病灶的编号不变。"
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._remove_lesion(int(lesion_id))

    def _remove_lesion(self, lesion_id: int) -> None:
        if self.study is None:
            return
        self._finish_active_stroke()
        self.editor.clear_pen()
        self.editor.clear_polygon()
        lesion_id = int(lesion_id)
        self.editor._push(self.study, self.lesions, self._selected)
        self.study.mask[self.study.mask == lesion_id] = 0
        self.lesions = [item for item in self.lesions if item.lesion_id != lesion_id]
        if self._selected == lesion_id:
            if self.lesions:
                self._selected = self.lesions[0].lesion_id
                self._box = self.lesions[0].box
                self._box_selected = True
            else:
                self._selected = None
                self._box = None
                self._box_selected = False
        self._set_dirty(True)
        self._fill_table()
        self._refresh()
        self.statusBar().showMessage(f"已删除病灶 {lesion_id} 的 ROI 和边界框，尚未保存")

    def _save(self) -> bool:
        if self.study is None:
            return False
        if self._annotation_error == self.study.folder or not owns_lock(self.study.folder):
            QMessageBox.warning(self, "停止保存", "标注加载失败或已失去编辑锁，请重新打开患者后再保存。")
            return False
        if self.editor.pen_points:
            QMessageBox.information(self, "请先完成画笔", "请先封闭画笔路径，或切换工具取消未完成的这一笔，再保存。")
            return False
        if self.editor._stroke:
            self._apply_edit(self.editor._finish_brush(self.study, self.lesions, self._selected))
        if self.editor._poly_drag is not None:
            QMessageBox.information(self, "请先完成多边形", "请松开多边形控制点后再保存。")
            return False
        try:
            table, nii = save_annotations(self.study, self.lesions, self.study.mask)
        except Exception as exc:
            _LOG.exception("保存失败：%s", self.study.folder)
            QMessageBox.warning(self, "保存失败", f"{exc}\n\n日志：{log_file()}")
            return False
        self._set_dirty(False)
        self._set_patient_status(self.study.folder, "已保存")
        self.statusBar().showMessage(f"已保存 {table.name} 和 {nii.name}")
        _LOG.info("已保存 %s 和 %s，病灶 %d", table, nii, len(self.lesions))
        return True

    def _set_patient_status(self, folder: Path, text: str) -> None:
        for row in range(self.browser.topLevelItemCount()):
            item = self.browser.topLevelItem(row)
            if item and item.data(0, Qt.ItemDataRole.UserRole) == str(folder):
                item.setText(1, text)
                return

    def _fill_table(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.lesions))
        selected_row = -1
        for row, lesion in enumerate(self.lesions):
            values = [
                str(lesion.lesion_id),
                f"{lesion.ct_k_min}–{lesion.ct_k_max}",
                f"{lesion.suv_max:.2f}",
                str(lesion.voxel_count),
            ]
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))
            button = QPushButton("删除")
            button.setProperty("danger", True)
            button.setToolTip("删除这一号的 ROI 和边界框，其他编号不变")
            button.clicked.connect(lambda _=False, lid=lesion.lesion_id: self._delete_one(lid))
            self.table.setCellWidget(row, 4, button)
            if lesion.lesion_id == self._selected:
                selected_row = row
        if selected_row >= 0:
            self.table.selectRow(selected_row)
        self.table.blockSignals(False)
        self.btn_delete.setEnabled(self._selected is not None)

    def _on_lesion_row(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.lesions):
            return
        lesion = self.lesions[row]
        if self._selected != lesion.lesion_id:
            self._finish_active_stroke()
            self.editor.clear_pen()
            self.editor.clear_polygon()
            self.editor.tool = "box"
            self._release_edit_buttons()
        self._selected = lesion.lesion_id
        self._box = lesion.box
        self._box_selected = True
        self._ijk = self._lesion_focus_ijk(lesion)
        self._ensure_outline()
        self._refresh()

    def _lesion_focus_ijk(self, lesion) -> tuple[int, int, int]:
        region = lesion.box.normalized()
        center = (
            int((region.i0 + region.i1) / 2),
            int((region.j0 + region.j1) / 2),
            int((region.k0 + region.k1) / 2),
        )
        if self.study is None:
            return center
        points = np.argwhere(self.study.mask == int(lesion.lesion_id))
        if len(points) == 0:
            return center
        med = np.median(points, axis=0)
        return int(med[0]), int(med[1]), int(med[2])

    def _focus_lesion(self, row: int) -> None:
        if row < 0 or row >= len(self.lesions) or self.study is None:
            return
        lesion = self.lesions[row]
        if self._selected != lesion.lesion_id:
            self._finish_active_stroke()
            self.editor.clear_pen()
            self.editor.clear_polygon()
            self.editor.tool = "box"
            self._release_edit_buttons()
        self._selected = lesion.lesion_id
        self._box = lesion.box
        self._box_selected = True
        self._ijk = self._lesion_focus_ijk(lesion)
        self._ensure_outline()
        self._fill_table()
        self._refresh()
        self.statusBar().showMessage(f"已回到病灶 {lesion.lesion_id} 的边界框和 ROI")

    def _release_edit_buttons(self) -> None:
        if not hasattr(self, "btn_brush"):
            return
        for button in (self.btn_brush, self.btn_pen, self.btn_poly):
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)
            button.setStyleSheet("")
        for view in self.views:
            view.set_edit_tool("box")
        self._update_tool_hint()

    def _on_outline(self, on: bool) -> None:
        if on and not self.lesions:
            self.btn_outline.blockSignals(True)
            self.btn_outline.setChecked(False)
            self.btn_outline.blockSignals(False)
            self.statusBar().showMessage("还没有病灶，无法显示边缘")
            return
        self.btn_outline.setStyleSheet(
            "QPushButton { border: 1px solid #7799b8; background: #2c4e69; color: #f2f7fb; }" if on else ""
        )
        self._refresh()

    def _set_mode(self, mode: str) -> None:
        self._mode = mode
        self._refresh()

    def _set_window(self, wl: float, ww: float) -> None:
        self.wl.setValue(wl)
        self.ww.setValue(ww)

    def _on_zoom(self, percent: int) -> None:
        for view in self.views:
            fit = getattr(view, "fit_range", None)
            if not fit:
                continue
            (x0, x1), (y0, y1) = fit
            current = view.box.viewRange()
            cx = sum(current[0]) / 2.0
            cy = sum(current[1]) / 2.0
            width = (x1 - x0) * 100.0 / max(int(percent), 1)
            height = (y1 - y0) * 100.0 / max(int(percent), 1)
            view.box.setRange(
                xRange=(cx - width / 2.0, cx + width / 2.0),
                yRange=(cy - height / 2.0, cy + height / 2.0),
                padding=0,
            )

    def _on_wheel(self, count: int) -> None:
        for view in self.views:
            view.set_wheel_slices(count)

    def _resolve_dirty(self) -> bool:
        if not self._dirty:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("未保存")
        box.setText("边界框或病灶 mask 已修改，还没有保存。")
        save = box.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("不保存", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is None or clicked == cancel:
            return False
        if clicked == save:
            return self._save()
        self._set_dirty(False)
        return True

    def _choose_root(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.statusBar().showMessage("请等待当前患者读取完成")
            return
        selected = QFileDialog.getExistingDirectory(self, "打开数据目录", str(self.data_root))
        if not selected:
            return
        if not self._resolve_dirty():
            return
        if self.study is not None:
            release_lock(self.study.folder)
            self.study = None
        self.lesions = []
        self._selected = None
        self._box = None
        self._box_selected = False
        self.editor.reset()
        self.btn_seed.setChecked(False)
        self._release_edit_buttons()
        self.table.setRowCount(0)
        self.box_info.setText("当前框：无")
        for view in self.views:
            view.image.clear()
            view.show_boxes([], None, None, False, 0, 0, 0)
            view.show_marks([])
            view.show_pen([])
            view.show_polygon([])
        self.data_root = Path(selected)
        self.reload_patients()
        self._store_settings()

    def _set_debug(self, on: bool) -> None:
        self.debug = bool(on)
        _LOG.setLevel(10 if on else 20)
        self._debug_box.setVisible(on)
        if on:
            self._reload_debug_text()
        self._update_status()

    def _reload_debug_text(self) -> None:
        path = log_file()
        if not path.is_file():
            self._debug_box.setPlainText(f"日志尚未写入：{path}")
            return
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        self._debug_box.setPlainText("\n".join(lines[-40:]))

    def _run_self_check(self) -> None:
        try:
            text = self_check()
        except Exception as exc:
            _LOG.exception("自检失败")
            QMessageBox.warning(self, "自检失败", f"{exc}\n\n日志：{log_file()}")
            return
        _LOG.info(text)
        self._reload_debug_text()
        QMessageBox.information(self, "自检", text)

    def _show_log(self) -> None:
        QMessageBox.information(self, "日志", f"严重错误和读取、保存记录写在：\n{log_file()}")

    def _about(self) -> None:
        QMessageBox.information(
            self, "关于",
            "这个程序用来在原始 CT 上框选病灶。\n\n"
            "CT 使用患者目录里的 CT.nii.gz，不是已经配到 PET 上的 CT_on_PET。\n"
            "PET 使用 PET_SUVbw.nii.gz，打开时按空间位置线性插值到 CT 的尺寸。\n\n"
            "三个断面上的矩形是同一个三维框。框内取 SUVmax，"
            "保留 SUV ≥ 41% SUVmax、并且和最大体素相连的区域。\n"
            "每个病灶一个编号，从 1 递增。所有病灶写在同一个 mask 里。\n\n"
            "坐标是 CT.nii.gz 的体素编号，从 0 开始，两端都包含。"
            "毫米坐标是这两个角上体素中心的位置，x 向患者右侧，y 向前，z 向头侧。\n\n"
            "保存到该患者目录的 mask 文件夹。别人已经打开同一名患者时会提示。",
        )

    def _restore_settings(self) -> None:
        path = _settings_path()
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        root = data.get("data_root")
        if root and Path(root).is_dir() and not list_patients(self.data_root):
            self.data_root = Path(root)

    def _store_settings(self) -> None:
        path = _settings_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"data_root": str(self.data_root)}, ensure_ascii=False), encoding="utf-8")
        except OSError:
            _LOG.warning("无法写入设置 %s", path)

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            event.ignore()
            self.statusBar().showMessage("正在读取患者，请读取完成后关闭")
            return
        self._finish_active_stroke()
        if not self._resolve_dirty():
            event.ignore()
            return
        if self.study is not None:
            release_lock(self.study.folder)
        self._store_settings()
        event.accept()


def _split_name(folder: Path) -> tuple[str, str]:
    from volume import parse_folder_name
    return parse_folder_name(folder)


def _ct_box(study: StudyVolume, box: Box) -> tuple[int, int, int, int, int, int]:
    from storage import canonical_box_to_ct
    return canonical_box_to_ct(study, box)


def _settings_path() -> Path:
    return log_file().parent / "settings.json"
