#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""把严重错误写到日志文件。打包成 exe 后日志放在 exe 旁边，写不了则放到用户目录。"""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

APP_NAME = "DLBCL_BBox"
LOG_NAME = "bbox_gui.log"
_READY = False
_LOG_FILE: Path | None = None


def log_directory() -> Path:
    """exe 同目录的 logs；不可写时用本地应用数据目录。"""
    if getattr(sys, "frozen", False):
        candidates = [Path(sys.executable).resolve().parent / "logs"]
        local = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME")
        if local:
            candidates.append(Path(local) / APP_NAME / "logs")
        else:
            candidates.append(Path.home() / f".{APP_NAME}" / "logs")
    else:
        candidates = [Path(__file__).resolve().parent / "logs"]
    for path in candidates:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return path
        except OSError:
            continue
    fallback = Path.home() / f".{APP_NAME}" / "logs"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def log_file() -> Path:
    if _LOG_FILE is None:
        return log_directory() / LOG_NAME
    return _LOG_FILE


def setup_logging(debug: bool = False) -> Path:
    """初始化滚动日志，并让未捕获异常进入同一文件。"""
    global _READY, _LOG_FILE
    path = log_directory() / LOG_NAME
    _LOG_FILE = path
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    if not _READY:
        handler = RotatingFileHandler(
            path, maxBytes=2_000_000, backupCount=5, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter(
            "%(asctime)s  %(levelname)s  %(name)s  %(message)s"
        ))
        root.addHandler(handler)
        stream = logging.StreamHandler()
        stream.setLevel(logging.DEBUG if debug else logging.WARNING)
        stream.setFormatter(logging.Formatter("%(levelname)s  %(message)s"))
        root.addHandler(stream)
        _READY = True
    else:
        root.setLevel(logging.DEBUG if debug else logging.INFO)
    logging.getLogger("bbox_gui").info("日志文件：%s  调试=%s", path, debug)
    return path


def get_logger(name: str = "bbox_gui") -> logging.Logger:
    return logging.getLogger(name)
