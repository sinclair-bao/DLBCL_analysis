"""Run UI regression tests with Windows fonts, bounded time and persistent logs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import threading


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return run_child_tests()
    root = Path(__file__).resolve().parent
    log = root / 'logs' / 'windows-build-tests.log'
    log.parent.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.setdefault('QT_QPA_PLATFORM', 'offscreen')
    fonts = Path(env.get('WINDIR', env.get('SystemRoot', 'C:/Windows'))) / 'Fonts'
    if os.name == 'nt' and fonts.is_dir():
        env['QT_QPA_FONTDIR'] = str(fonts)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUNBUFFERED'] = '1'
    command = [sys.executable, '-u', '-X', 'faulthandler', str(Path(__file__).resolve()), '--child']
    with log.open('w', encoding='utf-8') as handle:
        header = f'Qt platform: {env.get("QT_QPA_PLATFORM")}\nFont directory: {env.get("QT_QPA_FONTDIR", "system default")}\nTest timeout: {args.timeout}s\n'
        print(header, flush=True)
        handle.write(header)
        handle.flush()
        process = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        def relay():
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                print(line, end='', flush=True)
        reader = threading.Thread(target=relay, daemon=True)
        reader.start()
        try:
            code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                process.kill()
            process.wait()
            reader.join(timeout=5)
            message = f'\nTEST TIMEOUT: inspect {log}. No tests were skipped; packaging stopped.\n'
            handle.write(message)
            print(message, flush=True)
            return 124
        reader.join()
        process.stdout.close()
        print(f'\nTest exit code: {code}; log: {log}', flush=True)
        return code

def run_child_tests():
    import contextlib
    import faulthandler
    import traceback
    import unittest
    from unittest.mock import patch
    from PySide6.QtWidgets import QMessageBox

    faulthandler.dump_traceback_later(60, repeat=True)
    callback_errors = []
    def report_callback_error(kind, error, tb):
        callback_errors.append(error)
        traceback.print_exception(kind, error, tb)
    sys.excepthook = report_callback_error
    def unexpected_dialog(*args, **kwargs):
        details = ' | '.join(str(value) for value in args[1:])
        if args and isinstance(args[0], QMessageBox):
            details = args[0].windowTitle() + ' | ' + args[0].text()
        raise RuntimeError('Unexpected modal dialog during build tests: ' + details)
    try:
        with contextlib.ExitStack() as stack:
            # Tests expecting dialogs mock them locally; all other dialogs must
            # fail visibly instead of blocking an invisible offscreen event loop.
            for name in ('warning', 'critical', 'information', 'question', 'exec', 'exec_'):
                if hasattr(QMessageBox, name):
                    stack.enter_context(patch.object(QMessageBox, name, unexpected_dialog))
            suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent / 'tests'))
            result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() and not callback_errors else 1
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    raise SystemExit(main())
