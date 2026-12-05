#!/bin/bash
# Deja «¿Qué es esto?» lista para la presentación con un solo comando (macOS / Linux).
#   Terminal:  ./presentar.command        Finder: doble clic
# La primera vez crea el entorno .venv e instala lo necesario (requiere internet, unos 2 minutos).
# Después arranca sin internet: autotest del modelo, servidor HTTPS y QR para el celular.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python

if [ ! -x "$PY" ]; then
  echo "Primera vez: creando el entorno .venv…"
  BASE=""
  for c in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && \
       "$c" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 13)))'; then
      BASE="$c"; break
    fi
  done
  if [ -z "$BASE" ]; then
    echo "Falta Python 3.10 a 3.13. Instalalo desde https://www.python.org/downloads/ y volvé a ejecutar."
    exit 1
  fi
  "$BASE" -m venv .venv
fi

if ! "$PY" scripts/chequear_dependencias.py; then
  echo "Instalando las dependencias de la app (una sola vez)…"
  if "$PY" -m pip --version >/dev/null 2>&1; then
    "$PY" -m pip install -q --disable-pip-version-check -r requirements-app.txt
  elif command -v uv >/dev/null 2>&1; then
    uv pip install -q --python "$PY" -r requirements-app.txt
  else
    "$PY" -m ensurepip -q && "$PY" -m pip install -q --disable-pip-version-check -r requirements-app.txt
  fi
fi

exec "$PY" run.py presentar "$@"
