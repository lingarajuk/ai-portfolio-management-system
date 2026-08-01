@echo off
setlocal
set VENV_PYTHON=%~dp0.venv\Scripts\python.exe
set PYTHONPATH=%~dp0.venv\Lib\site-packages
"%VENV_PYTHON%" -m pytest -q
endlocal
