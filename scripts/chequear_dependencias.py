"""Sale con código 0 si están instaladas las dependencias de la app (requirements-app.txt).

Solo usa la biblioteca estándar: lo llaman presentar.command y presentar.bat antes de instalar nada.
"""
import importlib.util
import sys

MODULOS = ["numpy", "PIL", "pillow_heif", "yaml", "onnxruntime", "fastapi", "uvicorn", "cryptography", "qrcode"]

faltan = [m for m in MODULOS if importlib.util.find_spec(m) is None]
if importlib.util.find_spec("python_multipart") is None and importlib.util.find_spec("multipart") is None:
    faltan.append("python-multipart")
if faltan:
    print("Faltan:", ", ".join(faltan))
sys.exit(1 if faltan else 0)
