#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""每个患者目录下的 mask/：一个 CSV、一个标签 mask、一把编辑锁。"""

from __future__ import annotations

import csv
import json
import os
import socket
import shutil
import hashlib
import uuid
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
    "index_base", "ct_file", "pet_file", "tool", "method",
]
ZH = {
    "lesion_id": "病灶编号",
    "ct_i_min": "CT体素i最小", "ct_i_max": "CT体素i最大",
    "ct_j_min": "CT体素j最小", "ct_j_max": "CT体素j最大",
    "ct_k_min": "CT体素k最小", "ct_k_max": "CT体素k最大",
    "corner_min_x_mm": "最小角x_mm", "corner_min_y_mm": "最小角y_mm", "corner_min_z_mm": "最小角z_mm",
    "corner_max_x_mm": "最大角x_mm", "corner_max_y_mm": "最大角y_mm", "corner_max_z_mm": "最大角z_mm",
    "suv_max": "SUVmax", "suv_threshold": "SUV阈值", "voxel_count": "体素数",
    "method": "勾画方式",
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
    method: str = "suv41"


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
    recover_transaction(study)
    validate_annotations(study, lesions, mask)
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
                "method": lesion.method,
            }
            writer.writerow({ZH[key]: row[key] for key in FIELDS})
    manifest = out_dir / ".annotation_manifest.json"
    manifest_tmp = out_dir / ".annotation_manifest.tmp"
    manifest_tmp.write_text(json.dumps({"version": 2, "files": {
        nii_path.name: file_hash(tmp), table.name: file_hash(tmp_csv),
    }}), encoding="utf-8")
    commit_pair(study, [(tmp, nii_path), (tmp_csv, table), (manifest_tmp, manifest)])
    return table, nii_path


def load_annotations(study: StudyVolume) -> tuple[list[Lesion], np.ndarray, str]:
    """返回病灶、规范网格上的 mask，以及给界面看的说明。缺文件不是错误。"""
    recover_transaction(study)
    manifest = mask_dir(study.folder) / ".annotation_manifest.json"
    if manifest.exists():
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        for name, expected in metadata["files"].items():
            target = mask_dir(study.folder) / name
            if not target.is_file() or file_hash(target) != expected:
                raise ValueError("标注配对文件缺失或被改动，已停止载入，原件保留")
    if csv_path(study).is_file() != mask_path(study).is_file():
        raise ValueError("坐标表与 mask 必须成对存在；请从备份恢复，未载入不完整标注")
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
        if not np.all(np.isfinite(can)) or np.any(can < 0) or np.any(can > 65535) or np.any(can != np.floor(can)):
            raise ValueError("mask 标签必须为0至65535的整数")
        mask = np.array(can, dtype=np.uint16, copy=True)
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
                if item.get("index_base") not in (None, "", "0"):
                    raise ValueError("坐标表必须使用从0起的体素编号")
                for key, expected in (("ct_file", CT_NAME), ("pet_file", PET_NAME)):
                    if item.get(key) and item[key] != expected:
                        raise ValueError("坐标表来源图像文件与当前患者不一致")
                ct_box = tuple(parse_integer(item[key]) for key in (
                    "ct_i_min", "ct_i_max", "ct_j_min", "ct_j_max", "ct_k_min", "ct_k_max"
                ))
                box = ct_box_to_canonical(study, ct_box)
                lesions.append(Lesion(
                    lesion_id=parse_integer(item["lesion_id"]),
                    box=box,
                    ct_i_min=ct_box[0], ct_i_max=ct_box[1],
                    ct_j_min=ct_box[2], ct_j_max=ct_box[3],
                    ct_k_min=ct_box[4], ct_k_max=ct_box[5],
                    suv_max=float(item.get("suv_max") or 0),
                    suv_threshold=float(item.get("suv_threshold") or 0),
                    voxel_count=parse_integer(item.get("voxel_count") or 0),
                    method=item.get("method") or "legacy",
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
    validate_annotations(study, lesions, mask, check_enclosure=False)
    # Legacy manual masks can extend outside old search boxes. Expand on load,
    # keeping originals untouched until the user explicitly saves.
    for item in lesions:
        idx = np.argwhere(mask == item.lesion_id)
        if idx.size:
            lo, hi = idx.min(axis=0), idx.max(axis=0)
            b = item.box
            expanded = Box(min(b.i0,int(lo[0])),max(b.i1,int(hi[0])),min(b.j0,int(lo[1])),max(b.j1,int(hi[1])),min(b.k0,int(lo[2])),max(b.k1,int(hi[2])))
            if expanded != b:
                fixed = lesion_from_box(study,item.lesion_id,expanded,item.suv_max,item.suv_threshold,item.voxel_count)
                item.box = fixed.box
                for field in ("ct_i_min","ct_i_max","ct_j_min","ct_j_max","ct_k_min","ct_k_max"):
                    setattr(item,field,getattr(fixed,field))
                notes.append(f"病灶{item.lesion_id}的旧框已扩展至包含mask；原文件未改动")
    lesions.sort(key=lambda item: item.lesion_id)
    return lesions, mask, "；".join(notes)


def parse_integer(value):
    number = float(value)
    if not np.isfinite(number) or number != int(number):
        raise ValueError("编号、体素坐标和体素数必须是整数")
    return int(number)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sync_file(path):
    # Windows FlushFileBuffers requires a write-capable handle. All callers
    # synchronize files this application has just written or staged.
    with Path(path).open("r+b") as handle:
        os.fsync(handle.fileno())


def _sync_dir(path):
    if os.name != "nt":
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def recover_transaction(study):
    directory = mask_dir(study.folder)
    journal = directory / ".annotation_transaction.json"
    if not journal.exists():
        return
    items = json.loads(journal.read_text(encoding="utf-8"))
    # Journal stays present until every restoration is durable; recovery is idempotent.
    for item in items:
        target = directory / item["target"]
        if item["existed"]:
            backup = directory / item["backup"]
            if not backup.is_file():
                raise RuntimeError("保存事务备份缺失，停止恢复以保护原件")
            temp = target.with_name(target.name + ".recover")
            shutil.copyfile(backup, temp)
            _sync_file(temp)
            os.replace(temp, target)
        else:
            target.unlink(missing_ok=True)
    _sync_dir(directory)
    journal.unlink()
    _sync_dir(directory)
    # Retain the last recovery backups for manual review.


def commit_pair(study, replacements):
    directory = mask_dir(study.folder)
    journal = directory / ".annotation_transaction.json"
    token = uuid.uuid4().hex
    items = []
    for source, target in replacements:
        _sync_file(source)
        backup_dir = directory / ".annotation_backup"
        backup_dir.mkdir(exist_ok=True)
        backup = backup_dir / target.name
        existed = target.exists()
        if existed:
            # Stage backups before publishing the journal: interruption cannot
            # leave a journal referring to a half-written backup.
            staged = backup.with_name(backup.name + ".tmp")
            shutil.copyfile(target, staged)
            _sync_file(staged)
            os.replace(staged, backup)
            _sync_dir(backup_dir)
        items.append({"target": target.name, "backup": str(backup.relative_to(directory)), "existed": existed})
    staged = directory / (".journal_" + token)
    staged.write_text(json.dumps(items), encoding="utf-8")
    _sync_file(staged)
    os.replace(staged, journal)
    _sync_dir(directory)
    try:
        for source, target in replacements:
            os.replace(source, target)
        _sync_dir(directory)
        journal.unlink()
        _sync_dir(directory)
    except BaseException:
        # If rollback itself is blocked (e.g. disk unavailable), keep the journal
        # and fail closed. Next load/save retries recovery before reading either file.
        recover_transaction(study)
        raise


def validate_annotations(study, lesions, mask, check_enclosure=True):
    arr = np.asarray(mask)
    if arr.shape != study.ct.shape or not np.issubdtype(arr.dtype, np.integer) or np.any(arr < 0) or np.any(arr > 65535):
        raise ValueError("mask 尺寸或标签类型无效")
    ids = [item.lesion_id for item in lesions]
    if len(set(ids)) != len(ids) or any(lid < 1 or lid > 65535 for lid in ids):
        raise ValueError("病灶编号重复或超出1至65535")
    counts = np.bincount(arr.ravel().astype(np.int64), minlength=1)
    actual = set(np.flatnonzero(counts[1:]) + 1)
    if actual - set(ids):
        raise ValueError("mask 存在坐标表中没有的病灶编号")
    for item in lesions:
        b = item.box
        if b != b.normalized() or not (0 <= b.i0 <= b.i1 < arr.shape[0] and 0 <= b.j0 <= b.j1 < arr.shape[1] and 0 <= b.k0 <= b.k1 < arr.shape[2]):
            raise ValueError(f"病灶{item.lesion_id}的框越界")
        ct = (item.ct_i_min,item.ct_i_max,item.ct_j_min,item.ct_j_max,item.ct_k_min,item.ct_k_max)
        if canonical_box_to_ct(study,b) != ct:
            raise ValueError("病灶框的CT坐标不一致")
        count = int(counts[item.lesion_id]) if item.lesion_id < len(counts) else 0
        if count != item.voxel_count:
            raise ValueError(f"病灶{item.lesion_id}体素数与mask不符")
        if check_enclosure and count and int(np.count_nonzero(arr[b.i0:b.i1+1,b.j0:b.j1+1,b.k0:b.k1+1] == item.lesion_id)) != count:
            raise ValueError(f"病灶{item.lesion_id}的框未包含完整mask")
        if not np.isfinite(item.suv_max) or not np.isfinite(item.suv_threshold):
            raise ValueError("SUV统计值无效")


def remember_lesion_ids(study, lesions):
    path = mask_dir(study.folder) / ".lesion_id_highwater.json"
    high = int(json.loads(path.read_text())["maximum"]) if path.exists() else 0
    maximum = max(high, max((item.lesion_id for item in lesions), default=0), int(study.mask.max()))
    if not path.exists() or maximum > high:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"maximum": maximum}))
        _sync_file(tmp)
        os.replace(tmp, path)
        _sync_dir(path.parent)
    return maximum


def allocate_lesion_id(study, lesions):
    path = mask_dir(study.folder) / ".lesion_id_highwater.json"
    next_id = remember_lesion_ids(study, lesions) + 1
    if next_id > 65535:
        raise ValueError("病灶编号已达到65535，请联系维护人员")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"maximum": next_id}))
    _sync_file(tmp)
    os.replace(tmp, path)
    _sync_dir(path.parent)
    return next_id


def owns_lock(folder):
    try:
        data = json.loads((mask_dir(folder) / LOCK_NAME).read_text())
        return data.get("host") == socket.gethostname() and data.get("pid") == os.getpid()
    except (OSError, ValueError):
        return False


def acquire_lock(folder: Path) -> tuple[bool, str]:
    path = mask_dir(folder) / LOCK_NAME
    if not path.exists():
        return False, ""
    if owns_lock(folder):
        return False, ""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return True, "编辑锁损坏，请由维护人员确认后清理"
    return True, f"{data.get('user','')}@{data.get('host','')} 正在编辑这个患者"


def write_lock(folder: Path) -> None:
    if owns_lock(folder):
        return
    path = mask_dir(folder) / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"host":socket.gethostname(), "user":os.environ.get("USERNAME") or os.environ.get("USER", ""),
               "pid":os.getpid(), "started":datetime.now(timezone.utc).isoformat()}
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        raise RuntimeError("该患者已被其他程序锁定，未打开")


def release_lock(folder: Path) -> None:
    path = mask_dir(folder) / LOCK_NAME
    if owns_lock(folder):
        path.unlink(missing_ok=True)
