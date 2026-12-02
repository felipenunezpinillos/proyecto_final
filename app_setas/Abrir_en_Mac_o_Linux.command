#!/bin/bash
# Doble clic en Mac (o "bash Abrir_en_Mac_o_Linux.command" en Linux)
cd "$(dirname "$0")"
if [ ! -x ".venv/bin/python" ]; then
  echo "Primera vez: creando el entorno de Python..."
  python3 -m venv .venv || { echo "No se encontró Python 3. Instálelo desde python.org"; read -p "Enter para salir"; exit 1; }
fi
if [ ! -f ".venv/instalado.txt" ]; then
  echo "Instalando lo necesario. La primera vez tarda varios minutos..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt || { echo "Falló la instalación. Revise la conexión a internet."; read -p "Enter para salir"; exit 1; }
  echo ok > .venv/instalado.txt
fi
.venv/bin/python app.py "$@"
