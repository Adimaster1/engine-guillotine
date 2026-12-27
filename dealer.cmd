@echo off
rem Runs the kit's CLI with whatever python is on the PATH (your venv's, once activated),
rem else the Python 3.12 launcher.
where python >nul 2>nul
if errorlevel 1 goto launcher
python "%~dp0tools\cli.py" %*
exit /b %errorlevel%
:launcher
py -3.12 "%~dp0tools\cli.py" %*
exit /b %errorlevel%
