# -*- mode: python ; coding: utf-8 -*-
"""在 Windows 上由 build_windows.bat 调用。生成单个 exe。"""

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = collect_data_files("nibabel") + collect_data_files("skimage") + [("assets", "assets")]
hidden = collect_submodules("nibabel") + collect_submodules("skimage") + [
    "scipy.ndimage",
    "scipy.ndimage._ni_label",
    "pyqtgraph",
]

a = Analysis(
    ["app.py"],
    pathex=["."],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="DLBCL_BBox",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)
