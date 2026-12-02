@echo off
REM 在 64 位 Windows 上打包。合作者拿到 dist\DLBCL_BBox.exe 即可，不需要安装 Python。
cd /d "%~dp0"
py -3 -m pip install -r requirements.txt pyinstaller
if errorlevel 1 exit /b 1
py -3 -m PyInstaller --noconfirm --clean bbox_gui.spec
if errorlevel 1 exit /b 1
echo.
echo 生成文件：dist\DLBCL_BBox.exe
echo 把这一个 exe 发给合作者。日志会写在 exe 旁边的 logs 目录。
