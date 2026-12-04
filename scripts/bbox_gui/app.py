#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
病灶框选程序。

    conda activate data-analysis
    python scripts/bbox_gui/app.py
    python scripts/bbox_gui/app.py --debug
    python scripts/bbox_gui/app.py --data /path/to/image_for_finetune
"""

from __future__ import annotations

import argparse
import faulthandler
import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from logging_setup import get_logger, log_file, setup_logging  # noqa: E402

PROJECT = _HERE.parents[1]
DEFAULT_DATA = PROJECT / "data" / "image_for_finetune"
_SHOWING_ERROR = False


def _install_hooks(debug: bool) -> None:
    import logging

    from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    from PySide6.QtWidgets import QMessageBox

    log = get_logger("bbox_gui")
    log_handle = open(log_file(), "a", encoding="utf-8")
    faulthandler.enable(log_handle, all_threads=True)

    def _qt_message(mode, _context, message) -> None:
        if mode in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            log.error("Qt：%s", message)
        elif debug:
            log.debug("Qt：%s", message)

    qInstallMessageHandler(_qt_message)

    def _excepthook(exc_type, exc, tb) -> None:
        global _SHOWING_ERROR
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        log.critical("未捕获的错误\n%s", text)
        if _SHOWING_ERROR:
            return
        _SHOWING_ERROR = True
        try:
            QMessageBox.critical(
                None, "程序错误",
                f"程序遇到没有处理的错误，已经写入日志：\n{log_file()}\n\n{exc}",
            )
        except Exception:
            logging.getLogger("bbox_gui").exception("错误窗口也无法显示")
        finally:
            _SHOWING_ERROR = False

    sys.excepthook = _excepthook


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在原始 CT 上框选病灶并按 41% SUVmax 生成 mask")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="image_for_finetune 目录")
    parser.add_argument("--debug", action="store_true", help="打开调试记录和调试面板")
    parser.add_argument("--self-test", action="store_true", help="Run the release smoke test on synthetic data")
    parser.add_argument("--smoke-report", default="smoke-report.json", help="Release smoke report path")
    args = parser.parse_args(argv)
    if args.self_test:
        from release_smoke import run_smoke
        return run_smoke(args.smoke_report)
    setup_logging(debug=args.debug)

    from PySide6.QtWidgets import QApplication

    from main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("DLBCL病灶框选")
    _install_hooks(args.debug)
    window = MainWindow(args.data, debug=args.debug)
    window.show()
    get_logger("bbox_gui").info("程序已启动，数据目录 %s", args.data)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
