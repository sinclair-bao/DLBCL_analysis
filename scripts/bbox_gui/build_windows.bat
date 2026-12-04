@echo off
setlocal
cd /d "%~dp0"
py -3.11 -c "import sys,struct;sys.exit(0 if struct.calcsize('P')==8 else 1)" >nul 2>&1
if errorlevel 1 (
  echo Python 3.11 x64 is required on the BUILD computer only.
  echo End users do not need to install Python.
  echo Or use the included GitHub Actions Windows workflow.
  goto failed
)
if not exist ".build-venv\Scripts\python.exe" (
  py -3.11 -m venv .build-venv
  if errorlevel 1 goto failed
)
set "BUILD_PY=%CD%\.build-venv\Scripts\python.exe"
"%BUILD_PY%" -m pip install --only-binary=:all: -r requirements-windows-build.txt
if errorlevel 1 goto failed
set "QT_QPA_PLATFORM=offscreen"
set "QT_QPA_FONTDIR=%WINDIR%\Fonts"
echo [1/3] Running regression tests. Log: logs\windows-build-tests.log
"%BUILD_PY%" -u run_build_tests.py
if errorlevel 1 goto failed
echo [2/3] Building Windows EXE...
"%BUILD_PY%" -m PyInstaller --noconfirm --clean bbox_gui.spec
if errorlevel 1 goto failed
echo [3/3] Checking the packaged EXE...
"%BUILD_PY%" verify_windows_release.py
if errorlevel 1 goto failed
set "QT_QPA_PLATFORM="
echo.
echo SUCCESS: release\DLBCL_BBox_1.1.3_Windows_x64.zip
echo Send the release ZIP to end users. They only need to extract and run the EXE.
if not defined CI pause
exit /b 0
:failed
echo.
echo BUILD FAILED. Keep this window output for diagnosis.
if not defined CI pause
exit /b 1
