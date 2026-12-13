@echo off
cd /d "%~dp0"
if not exist "%~dp0external\MicroHarness\micro_harness\__init__.py" (
  if exist "%~dp0.git" (
    git submodule update --init --recursive
  )
)
"%~dp0.venv\Scripts\python.exe" "%~dp0launch.py" %*
