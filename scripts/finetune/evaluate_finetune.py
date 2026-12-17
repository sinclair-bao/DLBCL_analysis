#!/usr/bin/env python3
"""比较预测与手工标签：Dice、FPV、FNV（ml），以及 MTV、TLG、Dmax。

Dmax 是全部病灶体素中心之间的最大欧氏距离（mm）。
TLG = SUV 总和 × 体素体积（ml）。空掩膜的 Dmax 记为 nan，MTV/TLG 记为 0。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.stats import wilcoxon


def _case_id(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[: -len(".nii.gz")]
    return path.stem


def _voxel_ml(affine: np.ndarray) -> float:
    return float(abs(np.linalg.det(affine[:3, :3])) / 1000.0)


def _dmax_mm(mask: np.ndarray, affine: np.ndarray) -> float:
    ijk = np.argwhere(mask)
    if len(ijk) == 0:
        return float("nan")
    if len(ijk) == 1:
        return 0.0
    xyz = nib.affines.apply_affine(affine, ijk.astype(np.float64))
    if len(xyz) > 2000:
        try:
            hull = ConvexHull(xyz)
            xyz = xyz[hull.vertices]
        except Exception:
            pass
    # 凸包顶点通常很少，两两点距离可接受。
    diff = xyz[:, None, :] - xyz[None, :, :]
    return float(np.sqrt((diff * diff).sum(axis=-1).max()))


def _metrics(gt: np.ndarray, pred: np.ndarray, suv: np.ndarray, affine: np.ndarray) -> dict:
    gt = gt.astype(bool)
    pred = pred.astype(bool)
    ml = _voxel_ml(affine)
    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))
    denom = 2 * tp + fp + fn
    dice = 1.0 if denom == 0 else (2 * tp) / denom
    def volume_stats(mask: np.ndarray) -> tuple[float, float, float]:
        count = int(mask.sum())
        mtv = count * ml
        tlg = float(suv[mask].sum()) * ml if count else 0.0
        return mtv, tlg, _dmax_mm(mask, affine)

    mtv_gt, tlg_gt, dmax_gt = volume_stats(gt)
    mtv_pred, tlg_pred, dmax_pred = volume_stats(pred)
    return {
        "dice": dice,
        "fpv_ml": fp * ml,
        "fnv_ml": fn * ml,
        "mtv_gt_ml": mtv_gt,
        "mtv_pred_ml": mtv_pred,
        "tlg_gt": tlg_gt,
        "tlg_pred": tlg_pred,
        "dmax_gt_mm": dmax_gt,
        "dmax_pred_mm": dmax_pred,
    }


def _load_pred(path: Path) -> np.ndarray:
    data = np.asanyarray(nib.load(str(path)).dataobj)
    return data == 1


def _icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    data = np.column_stack([x, y]).astype(np.float64)
    n, k = data.shape
    if n < 3 or not np.isfinite(data).all():
        return float("nan")
    mean_subject = data.mean(axis=1)
    mean_rater = data.mean(axis=0)
    grand = data.mean()
    ss_subject = k * np.sum((mean_subject - grand) ** 2)
    ss_rater = n * np.sum((mean_rater - grand) ** 2)
    ss_total = np.sum((data - grand) ** 2)
    ss_error = ss_total - ss_subject - ss_rater
    ms_subject = ss_subject / (n - 1)
    ms_rater = ss_rater / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    return float((ms_subject - ms_error) / (ms_subject + (k - 1) * ms_error + k * (ms_rater - ms_error) / n))


def _bland_altman(manual: np.ndarray, auto: np.ndarray) -> dict:
    diff = auto - manual
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else float("nan")
    return {"bias": bias, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd, "sd": sd}


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    if np.allclose(diff, 0):
        return {"statistic": 0.0, "pvalue": 1.0}
    stat, p = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(stat), "pvalue": float(p)}


def evaluate(label_dir: Path, pred_dir: Path, image_dir: Path, out_csv: Path) -> pd.DataFrame:
    rows = []
    for label_path in sorted(label_dir.glob("*.nii.gz")):
        case_id = _case_id(label_path)
        pred_path = pred_dir / f"{case_id}.nii.gz"
        pet_path = image_dir / f"{case_id}_0001.nii.gz"
        if not pred_path.is_file():
            raise FileNotFoundError(pred_path)
        gt_img = nib.load(str(label_path))
        pred_img = nib.load(str(pred_path))
        pet_img = nib.load(str(pet_path))
        if gt_img.shape != pred_img.shape or not np.allclose(gt_img.affine, pred_img.affine, atol=1e-3):
            raise RuntimeError(f"{case_id} 预测与标签几何不一致")
        if pet_img.shape != gt_img.shape or not np.allclose(pet_img.affine, gt_img.affine, atol=1e-3):
            raise RuntimeError(f"{case_id} PET 与标签几何不一致")
        gt = np.asanyarray(gt_img.dataobj) > 0
        pred = _load_pred(pred_path)
        suv = np.asarray(pet_img.get_fdata(dtype=np.float32))
        row = {"case_id": case_id}
        row.update(_metrics(gt, pred, suv, gt_img.affine))
        rows.append(row)
        print(f"{case_id} dice={row['dice']:.3f} fpv={row['fpv_ml']:.1f} fnv={row['fnv_ml']:.1f}", flush=True)
    frame = pd.DataFrame(rows).sort_values("case_id")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    return frame


def compare(baseline: pd.DataFrame, finetuned: pd.DataFrame, out_json: Path, out_png: Path) -> None:
    merged = baseline.merge(finetuned, on="case_id", suffixes=("_zs", "_ft"))
    summary = {"n": int(len(merged))}
    for name in ("dice", "fpv_ml", "fnv_ml"):
        summary[name] = {
            "zeroshot_median": float(merged[f"{name}_zs"].median()),
            "finetune_median": float(merged[f"{name}_ft"].median()),
            "wilcoxon": _wilcoxon(merged[f"{name}_ft"].to_numpy(), merged[f"{name}_zs"].to_numpy()),
        }
    for name, gt_col, pred_zs, pred_ft in (
        ("mtv_ml", "mtv_gt_ml_zs", "mtv_pred_ml_zs", "mtv_pred_ml_ft"),
        ("tlg", "tlg_gt_zs", "tlg_pred_zs", "tlg_pred_ft"),
        ("dmax_mm", "dmax_gt_mm_zs", "dmax_pred_mm_zs", "dmax_pred_mm_ft"),
    ):
        manual = merged[gt_col].to_numpy()
        summary[name] = {
            "zeroshot_icc": _icc_a1(manual, merged[pred_zs].to_numpy()),
            "finetune_icc": _icc_a1(manual, merged[pred_ft].to_numpy()),
            "zeroshot_bland_altman": _bland_altman(manual, merged[pred_zs].to_numpy()),
            "finetune_bland_altman": _bland_altman(manual, merged[pred_ft].to_numpy()),
        }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _plot(merged, summary, out_png)
    print(json.dumps(summary, indent=2))


def _plot(merged: pd.DataFrame, summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, name, title in zip(axes, ("mtv_ml", "tlg", "dmax_mm"), ("MTV (ml)", "TLG", "Dmax (mm)")):
        gt = {"mtv_ml": "mtv_gt_ml_zs", "tlg": "tlg_gt_zs", "dmax_mm": "dmax_gt_mm_zs"}[name]
        pred = {"mtv_ml": "mtv_pred_ml_ft", "tlg": "tlg_pred_ft", "dmax_mm": "dmax_pred_mm_ft"}[name]
        manual = merged[gt].to_numpy()
        auto = merged[pred].to_numpy()
        mean = (manual + auto) / 2
        diff = auto - manual
        ba = summary[name]["finetune_bland_altman"]
        ax.scatter(mean, diff, s=18)
        ax.axhline(ba["bias"], color="C1")
        ax.axhline(ba["loa_low"], color="C1", ls="--")
        ax.axhline(ba["loa_high"], color="C1", ls="--")
        ax.set_title(title)
        ax.set_xlabel("mean")
        ax.set_ylabel("auto - manual")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--compare-csv", type=Path, default=None, help="零样本指标 CSV，与本次预测做配对比较")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-png", type=Path, default=None)
    args = parser.parse_args()
    frame = evaluate(args.labels, args.predictions, args.images, args.out_csv)
    print(f"n={len(frame)} median dice={frame['dice'].median():.3f}")
    if args.compare_csv is not None:
        compare(
            pd.read_csv(args.compare_csv),
            frame,
            args.out_json or args.out_csv.with_suffix(".json"),
            args.out_png or args.out_csv.with_name(args.out_csv.stem + "_bland_altman.png"),
        )


if __name__ == "__main__":
    main()
