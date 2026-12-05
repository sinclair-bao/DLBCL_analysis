"""Run the packaged application on a synthetic patient, without clinical data."""
from pathlib import Path
import json
import tempfile
import traceback


def run_smoke(report_path):
    report = {"passed": False, "checks": []}
    window = None
    try:
        import nibabel as nib
        import numpy as np
        from PySide6.QtCore import QEvent
        from PySide6.QtWidgets import QApplication
        from geometry import Box
        from main_window import MainWindow, VERSION
        from segment import self_check
        from storage import load_annotations, csv_path, mask_path
        from volume import load_study
        report["version"] = VERSION
        assets = Path(__file__).resolve().parent / "assets"
        for name in ("check.svg", "up.svg", "down.svg"):
            if not (assets / name).is_file():
                raise RuntimeError("Missing UI asset: " + name)
        report["checks"].append("bundled UI assets")
        self_check()
        report["checks"].append("SUV41 segmentation")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(prefix="bbox_release_smoke_") as temp:
            root = Path(temp)
            folder = root / "SMOKE_20261203"
            folder.mkdir()
            affine = np.array([[0,0,-3,40],[1.2,0,0,-20],[0,2.3,0,15],[0,0,0,1]], dtype=float)
            ct = np.zeros((9,11,13), np.float32)
            pet = ct.copy()
            pet[2:5,3:6,4:7] = 8
            pet[3,4,5] = 20
            for name, arr in (("CT", ct), ("PET_SUVbw", pet)):
                nib.save(nib.Nifti1Image(arr, affine), folder / (name + ".nii.gz"))
            window = MainWindow(root)
            if not window.load_patient(folder, sync=True):
                raise RuntimeError("Patient load failed")
            window.show()
            app.processEvents()
            report["checks"].append("Qt window and PET/CT loading")
            hot = tuple(int(v) for v in np.unravel_index(np.argmax(window.study.pet), window.study.pet.shape))
            shape = window.study.ct.shape
            window._box = Box(max(0,hot[0]-2),min(shape[0]-1,hot[0]+2),max(0,hot[1]-2),min(shape[1]-1,hot[1]+2),max(0,hot[2]-2),min(shape[2]-1,hot[2]+2))
            window._commit_box(None)
            if len(window.lesions) != 1 or not np.any(window.study.mask):
                raise RuntimeError("Lesion creation failed")
            before = window.study.mask.copy()
            if not window._save():
                raise RuntimeError("Save failed")
            lesions, mask, note = load_annotations(window.study)
            if len(lesions) != 1 or not np.array_equal(before, mask):
                raise RuntimeError("Annotation roundtrip differs")
            saved = nib.load(mask_path(window.study))
            if saved.shape != ct.shape or not np.allclose(saved.affine, affine):
                raise RuntimeError("Saved geometry differs")
            idx = np.argwhere(np.asarray(saved.dataobj) == 1)
            lo, hi = idx.min(0), idx.max(0)
            l = lesions[0]
            b = l.box
            # In this test the selected search box can exceed the mask bounds.
            if not (l.ct_i_min <= lo[0] <= hi[0] <= l.ct_i_max and l.ct_j_min <= lo[1] <= hi[1] <= l.ct_j_max and l.ct_k_min <= lo[2] <= hi[2] <= l.ct_k_max):
                raise RuntimeError("Saved lesion box does not contain mask")
            report["checks"].append("CSV and NIfTI save/reload with permuted axes")
            # Exercise the float RGB path used when fitting PET/CT into small
            # viewports. Previously tiny synthetic images missed this failure.
            for view in window.views:
                original_factors = view.image._computeDownsampleFactors
                try:
                    view.image._computeDownsampleFactors = lambda: (2, 2)
                    view.image.render()
                    if view.image.qimage is None or view.image.qimage.isNull():
                        raise RuntimeError("Downsampled PET/CT render failed")
                finally:
                    view.image._computeDownsampleFactors = original_factors
            report["checks"].append("all three views render with automatic downsampling")
            window.close()
            window = None
            app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        report["passed"] = True
    except Exception:
        report["error"] = traceback.format_exc()
    finally:
        if window is not None:
            window._set_dirty(False)
            window.close()
        output = Path(report_path).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["passed"] else 1
