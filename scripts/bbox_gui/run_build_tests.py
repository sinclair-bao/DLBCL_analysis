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
    args = parser.parse_args()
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
    boot = "import faulthandler,runpy;faulthandler.dump_traceback_later(60,repeat=True);runpy.run_module('unittest',run_name='__main__')"
    command = [sys.executable, '-u', '-X', 'faulthandler', '-c', boot, 'discover', '-s', str(root / 'tests'), '-v']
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

if __name__ == '__main__':
    raise SystemExit(main())
