#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""框、41% 分割、坐标往返和界面保存。"""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.orientations import io_orientation, ornt_transform

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from geometry import Box, display_to_voxel, map_index, voxel_to_display  # noqa: E402
from segment import self_check  # noqa: E402
from storage import list_patients  # noqa: E402
from volume import load_study  # noqa: E402


def _affine() -> np.ndarray:
    return np.array(
        [[-1.5, 0, 0, 40], [0, 1.5, 0, -30], [0, 0, 3.0, -10], [0, 0, 0, 1]],
        dtype=np.float64,
    )


def _write_patient(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    shape = (16, 18, 12)
    ct = np.zeros(shape, np.float32)
    ct[6:11, 7:12, 4:8] = 40
    pet_shape = (8, 9, 12)
    pet_affine = _affine().copy()
    pet_affine[0, 0] = -3.0
    pet_affine[1, 1] = 3.0
    pet = np.zeros(pet_shape, np.float32)
    pet[3:5, 3:5, 4:8] = 8
    pet[4, 4, 6] = 20
    nib.save(nib.Nifti1Image(ct, _affine()), str(folder / "CT.nii.gz"))
    nib.save(nib.Nifti1Image(pet, pet_affine), str(folder / "PET_SUVbw.nii.gz"))


class GeometryTests(unittest.TestCase):
    def test_self_check(self) -> None:
        self.assertIn("自检通过", self_check())

    def test_display_roundtrip(self) -> None:
        shape = (16, 18, 12)
        for plane, voxel in (
            ("axial", (3, 5, 7)),
            ("coronal", (4, 6, 2)),
            ("sagittal", (8, 1, 9)),
        ):
            col, row = voxel_to_display(plane, *voxel, shape)
            i, j, k = {"axial": (0, 0, voxel[2]), "coronal": (0, voxel[1], 0), "sagittal": (voxel[0], 0, 0)}[plane]
            back = display_to_voxel(plane, col, row, i, j, k, shape)
            self.assertEqual(back, voxel)

    def test_index_matches_nibabel(self) -> None:
        data = np.zeros((8, 9, 6), np.uint16)
        data[1, 2, 3] = 4
        img = nib.Nifti1Image(data, _affine())
        can = nib.as_closest_canonical(img)
        loc = tuple(int(v) for v in np.argwhere(np.asanyarray(can.dataobj) == 4)[0])
        back = map_index(
            loc, can.shape,
            ornt_transform(io_orientation(can.affine), io_orientation(img.affine)),
        )
        self.assertEqual(back, (1, 2, 3))

    def test_drag_keeps_the_other_axis(self) -> None:
        box = Box(0, 0, 0, 0, 0, 0).apply_drag("axial", (2, 3, 4), (6, 8, 4), reset_fixed=True)
        self.assertEqual((box.k0, box.k1), (4, 4))
        again = box.apply_drag("coronal", (2, 3, 1), (7, 3, 9), reset_fixed=False)
        self.assertEqual((again.j0, again.j1), (3, 8))
        self.assertEqual((again.k0, again.k1), (1, 9))
        self.assertEqual((again.i0, again.i1), (2, 7))


class AppTests(unittest.TestCase):
    def test_order_stays_fixed_and_files_roundtrip(self) -> None:
        from PySide6.QtWidgets import QApplication

        from logging_setup import setup_logging
        from main_window import MainWindow

        setup_logging(debug=True)
        _ = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("c009_20240103", "a001_20240101", "b005_20240102"):
                _write_patient(root / name)
            self.assertEqual(
                [path.name for path in list_patients(root)],
                ["a001_20240101", "b005_20240102", "c009_20240103"],
            )
            window = MainWindow(root)
            names = [window.browser.topLevelItem(i).text(0) for i in range(3)]
            self.assertEqual(
                names,
                ["a001  20240101", "b005  20240102", "c009  20240103"],
            )
            folder = root / "b005_20240102"
            self.assertTrue(window.load_patient(folder, sync=True))
            study = window.study
            self.assertIsNotNone(study)
            assert study is not None
            self.assertEqual(study.ct.shape, study.pet.shape)
            hot = tuple(int(v) for v in np.unravel_index(int(np.argmax(study.pet)), study.pet.shape))
            window._ijk = hot
            window._on_box_drag(
                "axial", (hot[0] - 2, hot[1] - 2, hot[2]), (hot[0] + 2, hot[1] + 2, hot[2]), True
            )
            kept_j = (window._box.j0, window._box.j1)
            window._on_box_drag(
                "coronal", (hot[0] - 2, hot[1], hot[2] - 2), (hot[0] + 2, hot[1], hot[2] + 2), True
            )
            self.assertEqual((window._box.j0, window._box.j1), kept_j)
            self.assertLessEqual(window._box.k0, hot[2])
            self.assertGreaterEqual(window._box.k1, hot[2])
            window._new_lesion()
            self.assertEqual([item.lesion_id for item in window.lesions], [1])
            self.assertTrue(window._dirty)
            self.assertTrue(window._save())
            saved_names = [window.browser.topLevelItem(i).text(0) for i in range(3)]
            self.assertEqual(saved_names, names)
            self.assertEqual(window.browser.topLevelItem(1).text(1), "已保存")
            self.assertEqual(window.browser.topLevelItem(0).text(1), "未勾画")
            table = folder / "mask" / "b005_20240102_lesions.csv"
            nii = folder / "mask" / "b005_20240102_lesion_mask.nii.gz"
            self.assertTrue(table.is_file())
            self.assertTrue(nii.is_file())
            with table.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["病灶编号"], "1")
            self.assertEqual(rows[0]["体素编号起点"], "0")
            mask = nib.load(str(nii))
            ct = nib.load(str(folder / "CT.nii.gz"))
            self.assertEqual(mask.shape, ct.shape)
            self.assertTrue(np.allclose(mask.affine, ct.affine, atol=1e-3))
            self.assertEqual(int(np.max(np.asanyarray(mask.dataobj))), 1)
            window.close()
            again = MainWindow(root)
            self.assertTrue(again.load_patient(folder, sync=True))
            self.assertEqual([item.lesion_id for item in again.lesions], [1])
            self.assertEqual(int(np.max(again.study.mask)), 1)
            again.close()


    def test_box_can_be_corrected_and_outlines_are_numbered(self) -> None:
        from PySide6.QtWidgets import QApplication

        from logging_setup import setup_logging
        from main_window import MainWindow
        from viewer import compose_slice

        setup_logging(debug=False)
        _ = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "p100_20240101"
            _write_same_grid(folder)
            window = MainWindow(Path(tmp))
            self.assertTrue(window.load_patient(folder, sync=True))
            peaks = _two_peaks(window.study.pet)
            self.assertNotEqual(peaks[0][0], peaks[1][0])
            self.assertEqual(peaks[0][1], peaks[1][1])
            for hot in peaks:
                window._clear_box()
                window._ijk = hot
                window._on_box_drag(
                    "axial", (hot[0] - 3, hot[1] - 3, hot[2]), (hot[0] + 3, hot[1] + 3, hot[2]), True
                )
                window._on_box_drag(
                    "coronal", (hot[0] - 3, hot[1], hot[2] - 2), (hot[0] + 3, hot[1], hot[2] + 2), True
                )
                window._new_lesion()
            self.assertEqual([item.lesion_id for item in window.lesions], [1, 2])

            window._ijk = peaks[0]
            window.btn_outline.setChecked(True)
            self.assertEqual(_mark_text(window.axial), ["1", "2"])
            self.assertEqual(_mark_text(window.coronal), ["1", "2"])
            self.assertEqual(_mark_text(window.sagittal), ["1"])
            window._ijk = peaks[1]
            window._refresh()
            self.assertEqual(_mark_text(window.sagittal), ["2"])
            window.btn_outline.setChecked(False)
            self.assertEqual(_mark_text(window.axial), [])

            square = np.zeros((9, 9), np.uint16)
            square[2:7, 2:7] = 1
            blank = np.zeros((9, 9), np.float32)
            rgb = compose_slice(
                blank, blank, square, mode="ct", wl=40, ww=400,
                suv_min=0, suv_max=10, fusion=0.4, selected_label=0, outline=True,
            )
            self.assertGreater(rgb[2, 4, 0], 0.9)
            self.assertLess(rgb[4, 4, 0], 0.5)

            kept = (window.study.mask == 2).copy()
            before = int(np.count_nonzero(window.study.mask == 1))
            window.table.selectRow(0)
            k_range = (window._box.k0, window._box.k1)
            center = window._ijk
            window._on_box_drag(
                "axial", (center[0] - 1, center[1] - 1, center[2]), (center[0] + 1, center[1] + 1, center[2]), True
            )
            self.assertEqual((window._box.k0, window._box.k1), k_range)
            window._update_lesion()
            self.assertEqual([item.lesion_id for item in window.lesions], [1, 2])
            self.assertTrue(np.array_equal(window.study.mask == 2, kept))
            self.assertLess(int(np.count_nonzero(window.study.mask == 1)), before)
            self.assertEqual(window.lesions[0].lesion_id, 1)
            self.assertTrue(window._save())
            window.close()


    def test_brush_pen_and_polygon_edit_the_selected_lesion(self) -> None:
        from PySide6.QtWidgets import QApplication

        from geometry import voxel_to_display
        from logging_setup import setup_logging
        from main_window import MainWindow

        setup_logging(debug=False)
        _ = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "p200_20240101"
            _write_same_grid(folder)
            window = MainWindow(Path(tmp))
            self.assertTrue(window.load_patient(folder, sync=True))
            hot = _two_peaks(window.study.pet)[0]
            window._ijk = hot
            window._on_box_drag(
                "axial", (hot[0] - 3, hot[1] - 3, hot[2]), (hot[0] + 3, hot[1] + 3, hot[2]), True
            )
            window._on_box_drag(
                "coronal", (hot[0] - 3, hot[1], hot[2] - 2), (hot[0] + 3, hot[1], hot[2] + 2), True
            )
            window._new_lesion()
            shape = window.study.ct.shape
            before = window.study.mask.copy()
            window.btn_brush.setChecked(True)
            self.assertEqual(window.editor.tool, "brush")
            col, row = voxel_to_display("axial", hot[0], min(shape[1] - 1, hot[1] + 6), hot[2], shape)
            window._on_tool_event("axial", col, row, "click", "left")
            self.assertGreater(int(np.count_nonzero(window.study.mask == 1)), int(np.count_nonzero(before == 1)))
            window._undo_edit()
            self.assertTrue(np.array_equal(window.study.mask, before))

            window.btn_pen.setChecked(True)
            occupied = np.argwhere(window.study.mask[:, :, hot[2]] == 1)
            edge_i = int(occupied[:, 0].max())
            edge_j = int(np.median(occupied[:, 1]))
            square = [
                voxel_to_display("axial", edge_i, edge_j, hot[2], shape),
                voxel_to_display("axial", min(shape[0] - 1, edge_i + 3), edge_j, hot[2], shape),
                voxel_to_display("axial", min(shape[0] - 1, edge_i + 3), min(shape[1] - 1, edge_j + 3), hot[2], shape),
                voxel_to_display("axial", edge_i, min(shape[1] - 1, edge_j + 3), hot[2], shape),
            ]
            window._on_tool_event("axial", square[0][0], square[0][1], "start", "left")
            for point in square[1:]:
                window._on_tool_event("axial", point[0], point[1], "move", "left")
            window._on_tool_event("axial", square[0][0], square[0][1], "finish", "left")
            added_count = int(np.count_nonzero(window.study.mask == 1))
            self.assertGreater(added_count, int(np.count_nonzero(before == 1)))
            ijk = (hot[0], hot[1], hot[2])
            window.editor.handle(
                window.study, window.lesions, 1, ijk, "axial", square[0][0], square[0][1], "start", "left",
                radius=5, subtract=True, pen_tolerance=3,
            )
            for point in square[1:]:
                window.editor.handle(
                    window.study, window.lesions, 1, ijk, "axial", point[0], point[1], "move", "left",
                    radius=5, subtract=True, pen_tolerance=3,
                )
            result = window.editor.handle(
                window.study, window.lesions, 1, ijk, "axial", square[0][0], square[0][1], "finish", "left",
                radius=5, subtract=True, pen_tolerance=3,
            )
            window._apply_edit(result)
            self.assertLess(int(np.count_nonzero(window.study.mask == 1)), added_count)
            window._undo_edit()

            window._ijk = hot
            window.btn_poly.setChecked(True)
            self.assertTrue(window.editor.poly_paths)
            self.assertEqual(window._style()["hide_label"], 1)
            anchor = window.editor.poly_paths[0][0]
            painted = window.study.mask.copy()
            window._on_tool_event("axial", float(anchor[0]), float(anchor[1]), "start", "left")
            window._on_tool_event("axial", float(anchor[0] + 4), float(anchor[1] + 3), "move", "left")
            window._on_tool_event("axial", float(anchor[0] + 4), float(anchor[1] + 3), "finish", "left")
            self.assertFalse(np.array_equal(window.study.mask, painted))
            window._undo_edit()
            self.assertTrue(np.array_equal(window.study.mask, painted))
            self.assertTrue(window._save())
            window.close()


def _write_same_grid(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    shape = (24, 24, 10)
    ct = np.zeros(shape, np.float32)
    pet = np.zeros(shape, np.float32)
    pet[4:11, 6:13, 3:8] = 10
    pet[7, 9, 5] = 20
    pet[14:21, 6:13, 3:8] = 10
    pet[17, 9, 5] = 20
    affine = _affine()
    nib.save(nib.Nifti1Image(ct, affine), str(folder / "CT.nii.gz"))
    nib.save(nib.Nifti1Image(pet, affine), str(folder / "PET_SUVbw.nii.gz"))


def _two_peaks(pet: np.ndarray) -> list[tuple[int, int, int]]:
    work = np.array(pet, copy=True)
    peaks = []
    for _ in range(2):
        hot = tuple(int(v) for v in np.unravel_index(int(np.argmax(work)), work.shape))
        peaks.append(hot)
        work[max(0, hot[0] - 4):hot[0] + 5, max(0, hot[1] - 4):hot[1] + 5, :] = 0
    return sorted(peaks)


def _mark_text(view) -> list[str]:
    return sorted(item.toPlainText() for item in view._marks)


class RealDataTests(unittest.TestCase):
    def test_finetune_example_grid(self) -> None:
        folder = Path("/home/sun/Documents/DLBCL/data/image_for_finetune/00123461_20240625")
        if not (folder / "CT.nii.gz").is_file():
            self.skipTest("示例患者不在这台机器上")
        study = load_study(folder)
        ct = nib.load(str(folder / "CT.nii.gz"))
        self.assertEqual(study.shape_original, tuple(int(v) for v in ct.shape))
        self.assertEqual(study.ct.shape, study.pet.shape)
        self.assertGreater(float(np.nanmax(study.pet)), 1.0)
        hot = np.unravel_index(int(np.nanargmax(study.pet)), study.pet.shape)
        world = study.affine_canonical @ np.array([hot[0], hot[1], hot[2], 1.0])
        pet = nib.load(str(folder / "PET_SUVbw.nii.gz"))
        pet_hot = np.unravel_index(int(np.nanargmax(np.asanyarray(pet.dataobj))), pet.shape)
        pet_world = pet.affine @ np.array([pet_hot[0], pet_hot[1], pet_hot[2], 1.0])
        self.assertLess(float(np.linalg.norm(world[:3] - pet_world[:3])), 8.0)


if __name__ == "__main__":
    unittest.main()
