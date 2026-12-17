#!/usr/bin/env python3
"""把 image_for_finetune 的 49 例写成 nnU-Net Dataset501 和 Dataset502。

CT 重采样到 2 mm 各向同性，PET 与二值病灶掩膜、器官标签对齐到同一网格。
没有手工掩膜的检查不写入。不修改 image_for_finetune 里的源文件。
"""

from __future__ import annotations

import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import nibabel.processing as nib_processing
import numpy as np

PROJECT = Path("/home/sun/Documents/DLBCL")
FINETUNE = PROJECT / "data" / "image_for_finetune"
RAW = Path(os.environ.get("nnUNet_raw", str(PROJECT / "autoPET" / "nnUNet_raw")))
DS501 = RAW / "Dataset501_DLBCL_Lesion"
DS502 = RAW / "Dataset502_DLBCL_Organ"
VOXEL_MM = 2.0
SKIP_NAMES = {"finetune_studies_review_outputs"}
# TotalSegmentator 全身多标签 -> AutoPET 器官头 1–9。头颈腺体（10）不在现有全身图里。
ORGAN_MAP = {
    1: 1,   # spleen
    2: 2,   # kidney right
    3: 2,   # kidney left
    5: 3,   # liver
    21: 4,  # bladder
    10: 5,  # lung
    11: 5,
    12: 5,
    13: 5,
    14: 5,
    90: 6,  # brain
    51: 7,  # heart
    6: 8,   # stomach
    22: 9,  # prostate
}

ORGAN_LABELS = {
    "background": 0,
    "spleen": 1,
    "kidney": 2,
    "liver": 3,
    "urinary_bladder": 4,
    "lung": 5,
    "brain": 6,
    "heart": 7,
    "stomach": 8,
    "prostate": 9,
    "head_glands": 10,
}


def _save_f32(data: np.ndarray, affine: np.ndarray, path: Path) -> None:
    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine)
    img.set_data_dtype(np.float32)
    nib.save(img, str(path))


def _save_u8(data: np.ndarray, affine: np.ndarray, path: Path) -> None:
    img = nib.Nifti1Image(np.asarray(data, dtype=np.uint8), affine)
    img.set_data_dtype(np.uint8)
    nib.save(img, str(path))


def _same_geometry(path_a: Path, path_b: Path) -> bool:
    a = nib.load(str(path_a))
    b = nib.load(str(path_b))
    return a.shape == b.shape and np.allclose(a.affine, b.affine, atol=1e-5)


def _remap_organs(labels: np.ndarray) -> np.ndarray:
    out = np.zeros(labels.shape, dtype=np.uint8)
    for src, dst in ORGAN_MAP.items():
        out[labels == src] = dst
    return out


def convert_case(case_dir: str) -> dict:
    case = Path(case_dir)
    case_id = case.name
    images = DS501 / "imagesTr"
    labels = DS501 / "labelsTr"
    organs = DS502 / "labelsTr"
    ct_out = images / f"{case_id}_0000.nii.gz"
    pet_out = images / f"{case_id}_0001.nii.gz"
    lesion_out = labels / f"{case_id}.nii.gz"
    organ_out = organs / f"{case_id}.nii.gz"
    mask_path = case / "mask" / f"{case_id}_lesion_mask.nii.gz"
    if not mask_path.is_file():
        return {"case_id": case_id, "status": "skipped", "reason": "没有手工掩膜"}

    ct_src = nib.load(str(case / "CT.nii.gz"))
    ct_iso = nib_processing.resample_to_output(ct_src, voxel_sizes=VOXEL_MM, order=3, cval=0.0)
    affine = ct_iso.affine
    shape = ct_iso.shape
    ct_data = np.asarray(ct_iso.get_fdata(dtype=np.float32))

    pet_src = nib.load(str(case / "PET_SUVbw.nii.gz"))
    pet_iso = nib_processing.resample_from_to(pet_src, (shape, affine), order=1, cval=0.0)
    pet_data = np.asarray(pet_iso.get_fdata(dtype=np.float32))

    mask_src = nib.load(str(mask_path))
    mask_iso = nib_processing.resample_from_to(mask_src, (shape, affine), order=0, cval=0.0)
    lesion = (np.asanyarray(mask_iso.dataobj) > 0).astype(np.uint8)
    src_fg = int(np.count_nonzero(np.asanyarray(mask_src.dataobj) > 0))
    if src_fg > 0 and int(lesion.sum()) == 0:
        raise RuntimeError(f"{case_id} 源掩膜有病灶，重采样后为空")

    tot_src = nib.load(str(case / "totalseg_wholebody.nii.gz"))
    tot = np.asanyarray(tot_src.dataobj)
    mapped = _remap_organs(tot)
    mapped_img = nib.Nifti1Image(mapped, tot_src.affine)
    organ_iso = nib_processing.resample_from_to(mapped_img, (shape, affine), order=0, cval=0.0)
    organ = np.asanyarray(organ_iso.dataobj).astype(np.uint8)
    if int(organ.max()) > 10:
        raise RuntimeError(f"{case_id} 器官标签超出 0–10: {int(organ.max())}")

    for folder in (images, labels, organs):
        folder.mkdir(parents=True, exist_ok=True)
    _save_f32(ct_data, affine, ct_out)
    _save_f32(pet_data, affine, pet_out)
    _save_u8(lesion, affine, lesion_out)
    _save_u8(organ, affine, organ_out)

    for path in (pet_out, lesion_out, organ_out):
        if not _same_geometry(ct_out, path):
            raise RuntimeError(f"{case_id} 几何不一致: {path.name}")

    return {
        "case_id": case_id,
        "status": "ok",
        "shape": list(shape),
        "spacing": [float(z) for z in nib.load(str(ct_out)).header.get_zooms()[:3]],
        "lesion_voxels": int(lesion.sum()),
        "source_lesion_voxels": src_fg,
        "organ_labels": [int(v) for v in np.unique(organ).tolist()],
        "ct_p01": float(np.percentile(ct_data, 1)),
        "ct_p99": float(np.percentile(ct_data, 99)),
        "pet_max": float(np.max(pet_data)),
    }


def _write_dataset_json(folder: Path, labels: dict, num_training: int, description: str) -> None:
    payload = {
        "channel_names": {"0": "CT", "1": "CT"},
        "labels": labels,
        "numTraining": num_training,
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "SimpleITKIO",
        "name": folder.name,
        "description": description,
    }
    (folder / "dataset.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    cases = sorted(
        p for p in FINETUNE.iterdir()
        if p.is_dir() and p.name not in SKIP_NAMES
    )
    workers = min(6, os.cpu_count() or 1)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(convert_case, str(p)): p.name for p in cases}
        for fut in as_completed(futures):
            case_id = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001
                row = {"case_id": case_id, "status": "error", "reason": str(exc), "trace": traceback.format_exc()}
            results.append(row)
            print(f"{row['status']:8} {case_id}", flush=True)

    ok = [r for r in results if r["status"] == "ok"]
    skipped = [r for r in results if r["status"] == "skipped"]
    errors = [r for r in results if r["status"] == "error"]
    if errors:
        for row in errors:
            print(row["trace"])
        raise SystemExit(f"{len(errors)} 例转换失败")
    if len(ok) != 49:
        raise SystemExit(f"成功例数是 {len(ok)}，预期 49")

    link = DS502 / "imagesTr"
    if link.is_symlink() or link.exists():
        if link.is_symlink():
            link.unlink()
        else:
            raise SystemExit(f"{link} 已存在且不是软链接")
    link.symlink_to(Path("..") / DS501.name / "imagesTr", target_is_directory=True)

    _write_dataset_json(
        DS501,
        {"background": 0, "lesion": 1},
        len(ok),
        "DLBCL 手工病灶。CT/PET 为 2 mm。掩膜最近邻后压成 0/1。",
    )
    _write_dataset_json(
        DS502,
        ORGAN_LABELS,
        len(ok),
        "由已有 totalseg_wholebody 重映射。head_glands（10）为空，未重跑 TotalSegmentator。",
    )
    manifest = {
        "num_training": len(ok),
        "skipped": [r["case_id"] for r in skipped],
        "cases": sorted(ok, key=lambda r: r["case_id"]),
    }
    out_manifest = DS501 / "conversion_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(ok)} cases, skipped {manifest['skipped']}")


if __name__ == "__main__":
    main()
