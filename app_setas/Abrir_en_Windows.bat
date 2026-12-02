@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Revision de bolsas de orellana
if not exist ".venv\Scripts\python.exe" (
  echo Primera vez: creando el entorno de Python...
  py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo No se encontro Python. Instale Python 3.10 a 3.12 desde python.org y marque "Add Python to PATH".
  pause
  exit /b 1
)
if not exist ".venv\instalado.txt" (
  echo Instalando lo necesario. La primera vez tarda varios minutos...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Fallo la instalacion. Revise la conexion a internet. & pause & exit /b 1)
  echo ok> ".venv\instalado.txt"
)
".venv\Scripts\python.exe" app.py %*
pause
