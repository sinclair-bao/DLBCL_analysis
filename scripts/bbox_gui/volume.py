#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""读取原始 CT，并把 PET_SUVbw 线性插值到该 CT 网格。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.orientations import io_orientation, ornt_transform
from nibabel.processing import resample_from_to

from logging_setup import get_logger

_LOG = get_logger("bbox_gui.volume")

CT_NAME = "CT.nii.gz"
PET_NAME = "PET_SUVbw.nii.gz"


@dataclass
class StudyVolume:
    folder: Path
    patient_id: str
    study_date: str
    ct: np.ndarray
    pet: np.ndarray
    mask: np.ndarray
    affine_canonical: np.ndarray
    affine_original: np.ndarray
    shape_original: tuple[int, int, int]
    spacing: tuple[float, float, float]
    ornt_can_to_orig: np.ndarray
    ornt_orig_to_can: np.ndarray
    ct_path: Path
    pet_path: Path


def parse_folder_name(folder: Path) -> tuple[str, str]:
    name = folder.name
    stem, sep, date = name.rpartition("_")
    if sep and len(date) == 8 and date.isdigit() and stem:
        return stem, date
    return name, ""


def load_study(folder: Path) -> StudyVolume:
    """CT 用 CT.nii.gz，不做预先重采样。PET 按世界坐标线性插值到规范 CT 网格。"""
    folder = Path(folder)
    ct_path = folder / CT_NAME
    pet_path = folder / PET_NAME
    if not ct_path.is_file() or not pet_path.is_file():
        raise FileNotFoundError(f"缺少 {CT_NAME} 或 {PET_NAME}：{folder}")
    _LOG.info("读取 %s", folder)
    ct_img = nib.load(str(ct_path))
    pet_img = nib.load(str(pet_path))
    ct_can = nib.as_closest_canonical(ct_img)
    pet_can = resample_from_to(pet_img, (ct_can.shape, ct_can.affine), order=1, mode="constant", cval=0.0)
    ct = np.asanyarray(ct_can.dataobj, dtype=np.float32)
    pet = np.asanyarray(pet_can.dataobj, dtype=np.float32)
    if ct.shape != pet.shape:
        raise RuntimeError(f"插值后 PET 尺寸 {pet.shape} 与 CT {ct.shape} 不一致")
    orig_ornt = io_orientation(ct_img.affine)
    can_ornt = io_orientation(ct_can.affine)
    patient_id, study_date = parse_folder_name(folder)
    zooms = tuple(float(v) for v in ct_can.header.get_zooms()[:3])
    _LOG.info(
        "患者 %s %s  原始CT %s  插值后 %s  PET文件 %s",
        patient_id, study_date, tuple(int(v) for v in ct_img.shape), ct.shape, tuple(int(v) for v in pet_img.shape),
    )
    return StudyVolume(
        folder=folder,
        patient_id=patient_id,
        study_date=study_date,
        ct=ct,
        pet=pet,
        mask=np.zeros(ct.shape, dtype=np.uint16),
        affine_canonical=np.asarray(ct_can.affine, dtype=np.float64),
        affine_original=np.asarray(ct_img.affine, dtype=np.float64),
        shape_original=tuple(int(v) for v in ct_img.shape),
        spacing=zooms,
        ornt_can_to_orig=ornt_transform(can_ornt, orig_ornt),
        ornt_orig_to_can=ornt_transform(orig_ornt, can_ornt),
        ct_path=ct_path,
        pet_path=pet_path,
    )
