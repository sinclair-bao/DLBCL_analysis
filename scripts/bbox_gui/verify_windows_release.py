"""Check the actual frozen Windows EXE, then assemble the portable release."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile
import importlib.metadata

root = Path(__file__).resolve().parent
exe = root / 'dist' / 'DLBCL_BBox.exe'
if os.name != 'nt' or not exe.is_file():
    raise SystemExit('Build this release on Windows x64 first.')
report = root / 'dist' / 'smoke-report.json'
report.unlink(missing_ok=True)
env = os.environ.copy()
env['QT_QPA_PLATFORM'] = 'offscreen'
fonts = Path(env.get('WINDIR', env.get('SystemRoot', 'C:/Windows'))) / 'Fonts'
if fonts.is_dir():
    env['QT_QPA_FONTDIR'] = str(fonts)
process = subprocess.run([str(exe), '--self-test', '--smoke-report', str(report)], env=env, timeout=180)
if process.returncode or not report.is_file() or not json.loads(report.read_text(encoding='utf-8')).get('passed'):
    raise SystemExit('Packaged EXE smoke test failed. Inspect dist/smoke-report.json.')
release = root / 'release'
release.mkdir(exist_ok=True)
package = release / 'DLBCL_BBox_1.1.4_Windows_x64.zip'
notices = root / 'dist' / 'THIRD_PARTY_LICENSES'
notices.mkdir(exist_ok=True)
# Include installed distribution license/notice files alongside the EXE.
for distribution in importlib.metadata.distributions():
    name = distribution.metadata.get('Name', 'unknown')
    for item in distribution.files or []:
        path = str(item).replace('\\','/')
        if '.dist-info/' not in path or not any(t in Path(path).name.lower() for t in ('license','copying','notice')):
            continue
        source = Path(distribution.locate_file(item))
        if source.is_file():
            destination = notices / name / Path(path).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
with zipfile.ZipFile(package, 'w', zipfile.ZIP_DEFLATED) as archive:
    archive.write(exe, exe.name)
    archive.write(root / '操作手册.md', '操作手册.md')
    if (root / '操作手册.pdf').is_file():
        archive.write(root / '操作手册.pdf', '操作手册.pdf')
    archive.write(root / 'Windows用户说明.txt', '使用说明.txt')
    archive.write(report, '构建自检结果.json')
    for item in notices.rglob('*'):
        if item.is_file():archive.write(item, str(item.relative_to(root / 'dist')))
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    archive.writestr('SHA256.txt', f'{digest}  {exe.name}\n')
(root / 'dist' / 'build-dependencies.txt').write_text(subprocess.check_output([os.sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
print(package)
