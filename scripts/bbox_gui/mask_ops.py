"""病灶编辑的圆盘光栅化（从同项目 gui/mask_ops.py 独立封装）。"""
import numpy as np
from geometry import display_to_voxel

def paint_disk(
    mask: np.ndarray,
    view: str,
    i: int,
    j: int,
    k: int,
    col: float,
    row: float,
    radius: int,
    label: int,
) -> None:
    """在当前切片平面画圆盘。label=0 为擦除。"""
    ci, cj, ck = display_to_voxel(view, col, row, i, j, k, mask.shape)
    r = max(int(radius), 1)
    nx, ny, nz = mask.shape
    if view == "axial":
        i0, i1 = max(0, ci - r), min(nx, ci + r + 1)
        j0, j1 = max(0, cj - r), min(ny, cj + r + 1)
        ii, jj = np.ogrid[i0:i1, j0:j1]
        disk = (ii - ci) ** 2 + (jj - cj) ** 2 <= r * r
        sl = mask[i0:i1, j0:j1, ck]
        sl[disk] = label
    elif view == "coronal":
        i0, i1 = max(0, ci - r), min(nx, ci + r + 1)
        k0, k1 = max(0, ck - r), min(nz, ck + r + 1)
        ii, kk = np.ogrid[i0:i1, k0:k1]
        disk = (ii - ci) ** 2 + (kk - ck) ** 2 <= r * r
        sl = mask[i0:i1, cj, k0:k1]
        sl[disk] = label
    else:
        j0, j1 = max(0, cj - r), min(ny, cj + r + 1)
        k0, k1 = max(0, ck - r), min(nz, ck + r + 1)
        jj, kk = np.ogrid[j0:j1, k0:k1]
        disk = (jj - cj) ** 2 + (kk - ck) ** 2 <= r * r
        sl = mask[ci, j0:j1, k0:k1]
        sl[disk] = label
