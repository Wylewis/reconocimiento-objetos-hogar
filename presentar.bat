@echo off
rem Deja "Que es esto?" lista para la presentacion con un solo comando (Windows).
rem   Doble clic en presentar.bat, o en una terminal:  presentar.bat
rem La primera vez crea el entorno .venv e instala lo necesario (requiere internet, unos 2 minutos).
chcp 65001 >nul
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo Primera vez: creando el entorno .venv...
  py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist "%PY%" (
  echo Falta Python 3.10 a 3.13. Instalalo desde https://www.python.org/downloads/ y volve a ejecutar.
  pause
  exit /b 1
)

"%PY%" scripts\chequear_dependencias.py
if errorlevel 1 (
  echo Instalando las dependencias de la app, una sola vez...
  "%PY%" -m pip install -q --disable-pip-version-check -r requirements-app.txt
)

"%PY%" run.py presentar %*
pause
