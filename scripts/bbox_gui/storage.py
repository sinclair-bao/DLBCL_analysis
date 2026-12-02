#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""每个患者目录下的 mask/：一个 CSV、一个标签 mask、一把编辑锁。"""

from __future__ import annotations

import csv
import json
import os
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation

from geometry import Box, map_box, voxel_center_mm
from volume import CT_NAME, PET_NAME, StudyVolume

MASK_DIR = "mask"
LOCK_NAME = ".annotator.lock"
TOOL_ID = "bbox_gui-1"

# 编号从 0 起，对应 CT.nii.gz 的体素，含两端。
FIELDS = [
    "lesion_id",
    "ct_i_min", "ct_i_max", "ct_j_min", "ct_j_max", "ct_k_min", "ct_k_max",
    "corner_min_x_mm", "corner_min_y_mm", "corner_min_z_mm",
    "corner_max_x_mm", "corner_max_y_mm", "corner_max_z_mm",
    "suv_max", "suv_threshold", "voxel_count",
    "index_base", "ct_file", "pet_file", "tool",
]
ZH = {
    "lesion_id": "病灶编号",
    "ct_i_min": "CT体素i最小", "ct_i_max": "CT体素i最大",
    "ct_j_min": "CT体素j最小", "ct_j_max": "CT体素j最大",
    "ct_k_min": "CT体素k最小", "ct_k_max": "CT体素k最大",
    "corner_min_x_mm": "最小角x_mm", "corner_min_y_mm": "最小角y_mm", "corner_min_z_mm": "最小角z_mm",
    "corner_max_x_mm": "最大角x_mm", "corner_max_y_mm": "最大角y_mm", "corner_max_z_mm": "最大角z_mm",
    "suv_max": "SUVmax", "suv_threshold": "SUV阈值", "voxel_count": "体素数",
    "index_base": "体素编号起点", "ct_file": "CT文件", "pet_file": "PET文件", "tool": "软件",
}
_FROM_ZH = {label: key for key, label in ZH.items()}


@dataclass
class Lesion:
    lesion_id: int
    box: Box
    ct_i_min: int
    ct_i_max: int
    ct_j_min: int
    ct_j_max: int
    ct_k_min: int
    ct_k_max: int
    suv_max: float
    suv_threshold: float
    voxel_count: int


def mask_dir(folder: Path) -> Path:
    return Path(folder) / MASK_DIR


def csv_path(study: StudyVolume) -> Path:
    return mask_dir(study.folder) / f"{study.patient_id}_{study.study_date}_lesions.csv"


def mask_path(study: StudyVolume) -> Path:
    return mask_dir(study.folder) / f"{study.patient_id}_{study.study_date}_lesion_mask.nii.gz"


def list_patients(root: Path) -> list[Path]:
    """按文件夹名字母序固定排列。保存病灶不会改变这个顺序。"""
    root = Path(root)
    if not root.is_dir():
        return []
    found = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        if (child / CT_NAME).is_file() and (child / PET_NAME).is_file():
            found.append(child)
    return sorted(found, key=lambda path: path.name)


def has_saved_mask(folder: Path) -> bool:
    folder = Path(folder)
    return any(folder.joinpath(MASK_DIR).glob("*_lesion_mask.nii.gz"))


def canonical_box_to_ct(study: StudyVolume, box: Box) -> tuple[int, int, int, int, int, int]:
    region = box.normalized()
    return map_box(
        region.i0, region.i1, region.j0, region.j1, region.k0, region.k1,
        study.ct.shape, study.ornt_can_to_orig,
    )


def ct_box_to_canonical(study: StudyVolume, ct_box: tuple[int, int, int, int, int, int]) -> Box:
    i0, i1, j0, j1, k0, k1 = map_box(*ct_box, study.shape_original, study.ornt_orig_to_can)
    return Box(i0, i1, j0, j1, k0, k1)


def _world_corners(study: StudyVolume, ct_box: tuple[int, ...]) -> tuple[float, ...]:
    i0, i1, j0, j1, k0, k1 = ct_box
    a = voxel_center_mm(study.affine_original, i0, j0, k0)
    b = voxel_center_mm(study.affine_original, i1, j1, k1)
    return (*a, *b)


def lesion_from_box(study: StudyVolume, lesion_id: int, box: Box, suv_max: float,
                    threshold: float, voxel_count: int) -> Lesion:
    ct_box = canonical_box_to_ct(study, box)
    return Lesion(
        lesion_id=int(lesion_id),
        box=box.normalized(),
        ct_i_min=ct_box[0], ct_i_max=ct_box[1],
        ct_j_min=ct_box[2], ct_j_max=ct_box[3],
        ct_k_min=ct_box[4], ct_k_max=ct_box[5],
        suv_max=float(suv_max),
        suv_threshold=float(threshold),
        voxel_count=int(voxel_count),
    )


def save_annotations(study: StudyVolume, lesions: list[Lesion], mask: np.ndarray) -> tuple[Path, Path]:
    out_dir = mask_dir(study.folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    original = apply_orientation(np.asarray(mask, dtype=np.uint16), study.ornt_can_to_orig)
    if tuple(original.shape) != study.shape_original:
        raise RuntimeError(
            f"mask 尺寸 {original.shape} 与 CT.nii.gz {study.shape_original} 不一致，已停止保存"
        )
    img = nib.Nifti1Image(np.ascontiguousarray(original, dtype=np.uint16), study.affine_original)
    img.header.set_xyzt_units("mm", "sec")
    img.header["descrip"] = b"bbox_gui 41pct SUVmax labels"
    nii_path = mask_path(study)
    tmp = nii_path.with_name(nii_path.name + ".tmp.nii.gz")
    nib.save(img, str(tmp))
    os.replace(tmp, nii_path)

    table = csv_path(study)
    tmp_csv = table.with_suffix(".csv.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=[ZH[key] for key in FIELDS])
        writer.writeheader()
        for lesion in lesions:
            ct_box = (
                lesion.ct_i_min, lesion.ct_i_max, lesion.ct_j_min, lesion.ct_j_max,
                lesion.ct_k_min, lesion.ct_k_max,
            )
            world = _world_corners(study, ct_box)
            row = {
                "lesion_id": lesion.lesion_id,
                "ct_i_min": lesion.ct_i_min, "ct_i_max": lesion.ct_i_max,
                "ct_j_min": lesion.ct_j_min, "ct_j_max": lesion.ct_j_max,
                "ct_k_min": lesion.ct_k_min, "ct_k_max": lesion.ct_k_max,
                "corner_min_x_mm": round(world[0], 3),
                "corner_min_y_mm": round(world[1], 3),
                "corner_min_z_mm": round(world[2], 3),
                "corner_max_x_mm": round(world[3], 3),
                "corner_max_y_mm": round(world[4], 3),
                "corner_max_z_mm": round(world[5], 3),
                "suv_max": round(lesion.suv_max, 4),
                "suv_threshold": round(lesion.suv_threshold, 4),
                "voxel_count": lesion.voxel_count,
                "index_base": 0,
                "ct_file": CT_NAME,
                "pet_file": PET_NAME,
                "tool": TOOL_ID,
            }
            writer.writerow({ZH[key]: row[key] for key in FIELDS})
    os.replace(tmp_csv, table)
    return table, nii_path


def load_annotations(study: StudyVolume) -> tuple[list[Lesion], np.ndarray, str]:
    """返回病灶、规范网格上的 mask，以及给界面看的说明。缺文件不是错误。"""
    notes: list[str] = []
    mask = np.zeros(study.ct.shape, dtype=np.uint16)
    nii = mask_path(study)
    if nii.is_file():
        img = nib.load(str(nii))
        if tuple(int(v) for v in img.shape) != study.shape_original:
            raise ValueError(f"已有 mask 尺寸 {img.shape} 与当前 CT {study.shape_original} 不同")
        if not np.allclose(img.affine, study.affine_original, atol=1e-2):
            raise ValueError("已有 mask 的坐标与 CT.nii.gz 不一致，没有载入")
        can = apply_orientation(np.asanyarray(img.dataobj), study.ornt_orig_to_can)
        if tuple(can.shape) != study.ct.shape:
            raise ValueError("把已有 mask 转回显示网格后尺寸不一致")
        mask = np.asanyarray(can, dtype=np.uint16)
    elif csv_path(study).is_file():
        notes.append("只有坐标表，没有 mask")

    lesions: list[Lesion] = []
    table = csv_path(study)
    if table.is_file():
        with table.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for raw in reader:
                item = {_FROM_ZH.get(key, key): value for key, value in raw.items()}
                if not (item.get("lesion_id") or "").strip():
                    continue
                ct_box = tuple(int(float(item[key])) for key in (
                    "ct_i_min", "ct_i_max", "ct_j_min", "ct_j_max", "ct_k_min", "ct_k_max"
                ))
                box = ct_box_to_canonical(study, ct_box)
                lesions.append(Lesion(
                    lesion_id=int(float(item["lesion_id"])),
                    box=box,
                    ct_i_min=ct_box[0], ct_i_max=ct_box[1],
                    ct_j_min=ct_box[2], ct_j_max=ct_box[3],
                    ct_k_min=ct_box[4], ct_k_max=ct_box[5],
                    suv_max=float(item.get("suv_max") or 0),
                    suv_threshold=float(item.get("suv_threshold") or 0),
                    voxel_count=int(float(item.get("voxel_count") or 0)),
                ))
    elif nii.is_file():
        notes.append("只有 mask，没有坐标表，框按 mask 的外接范围显示")
        for lid in [int(v) for v in np.unique(mask) if int(v) > 0]:
            idx = np.argwhere(mask == lid)
            lo = idx.min(axis=0)
            hi = idx.max(axis=0)
            box = Box(int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2]))
            ct_box = canonical_box_to_ct(study, box)
            lesions.append(Lesion(
                lid, box, ct_box[0], ct_box[1], ct_box[2], ct_box[3], ct_box[4], ct_box[5],
                0.0, 0.0, int(idx.shape[0]),
            ))
    lesions.sort(key=lambda item: item.lesion_id)
    return lesions, mask, "；".join(notes)


def acquire_lock(folder: Path) -> tuple[bool, str]:
    """返回 (是否已有别人的锁, 说明)。调用方决定要不要继续，继续则会覆盖锁。"""
    path = mask_dir(folder) / LOCK_NAME
    if not path.is_file():
        return False, ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, ""
    owner = f"{data.get('user') or ''}@{data.get('host') or ''}".strip("@")
    when = data.get("started") or ""
    if data.get("host") == socket.gethostname() and int(data.get("pid") or -1) == os.getpid():
        return False, ""
    return True, f"{owner} 从 {when} 起正在编辑这个患者"


def write_lock(folder: Path) -> None:
    path = mask_dir(folder) / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "host": socket.gethostname(),
        "user": os.environ.get("USERNAME") or os.environ.get("USER") or "",
        "pid": os.getpid(),
        "started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def release_lock(folder: Path) -> None:
    path = mask_dir(folder) / LOCK_NAME
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if data.get("host") == socket.gethostname() and int(data.get("pid") or -1) == os.getpid():
        path.unlink(missing_ok=True)
        try:
            path.parent.rmdir()
        except OSError:
            pass
