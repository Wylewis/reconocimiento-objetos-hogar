"""Servidor de la aplicación: FastAPI (API + página web) y ONNX Runtime para la inferencia.

Arquitectura: navegador (cámara) --foto--> /api/reconocer --> Reconocedor (modelo ONNX)
                                                          --> fichas/productos.json (base de fichas)
"""
from __future__ import annotations

import io
import socket
import subprocess
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError

from src.config import RAIZ, cargar_config, cargar_fichas, dir_modelo, elegir_modelo_app
from src.datos import cargar_imagen
from src.reconocedor import Reconocedor

ESTATICOS = Path(__file__).parent / "static"
MAX_BYTES = 25 * 1024 * 1024


def crear_app(cfg: dict | None = None) -> FastAPI:
    cfg = cfg or cargar_config()
    tipo, metodo, nombre_modelo = elegir_modelo_app(cfg)
    rec = Reconocedor(dir_modelo(cfg, tipo), backend=cfg["app"]["backend"], metodo=metodo)
    fichas = cargar_fichas(cfg)

    def nombre(pid: str) -> str:
        return fichas["productos"].get(pid, {}).get("nombre", pid)

    app = FastAPI(title="Reconocimiento visual de productos")

    @app.get("/api/info")
    def info():
        return {
            "entorno": fichas["entorno"], "descripcion": fichas["descripcion"],
            "modelo": nombre_modelo, "detalle_modelo": rec.descripcion(),
            "backend": f"{rec.backend} {rec.variante or ''}".strip(),
            "umbral": rec.umbral, "recorte": rec.recorte,
            "productos": [{"id": c, "nombre": nombre(c)} for c in rec.clases],
        }

    @app.post("/api/reconocer")
    def reconocer(imagen: UploadFile = File(...)):
        t0 = time.perf_counter()
        datos = imagen.file.read()
        if len(datos) > MAX_BYTES:
            raise HTTPException(413, "La imagen supera los 25 MB.")
        try:
            img = cargar_imagen(io.BytesIO(datos))
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "El archivo no es una imagen válida.") from None
        r = rec.predecir(img)
        ficha = fichas["productos"].get(r["clase"], {})
        return {
            "reconocido": r["reconocido"],
            # Bajo el umbral NO se envía ficha: así la app nunca muestra la ficha de otro producto.
            "producto": ({"id": r["clase"], "nombre": nombre(r["clase"]), "campos": ficha.get("campos", {})}
                         if r["reconocido"] else None),
            "mejor_candidato": {"id": r["clase"], "nombre": nombre(r["clase"])},
            "confianza": r["confianza"],
            "umbral": r["umbral"],
            "ranking": [{"id": x["clase"], "nombre": nombre(x["clase"]), "puntaje": x["puntaje"]}
                        for x in r["ranking"][:3]],
            "latencia_modelo_ms": r["latencia_modelo_ms"],
            "latencia_servidor_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    app.mount("/", StaticFiles(directory=ESTATICOS, html=True), name="estaticos")
    return app


def _ip_local() -> str | None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # UDP: no envía nada, solo elige la interfaz de red
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def _certificado(ip: str | None) -> tuple[str, str]:
    """Certificado autofirmado en certs/ (se genera una sola vez con openssl)."""
    d = RAIZ / "certs"
    cert, clave = d / "cert.pem", d / "key.pem"
    if not cert.exists():
        d.mkdir(exist_ok=True)
        san = "subjectAltName=DNS:localhost,IP:127.0.0.1" + (f",IP:{ip}" if ip else "")
        base = ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
                "-keyout", str(clave), "-out", str(cert), "-subj", "/CN=reconocimiento-productos"]
        if subprocess.run(base + ["-addext", san], capture_output=True).returncode != 0:
            subprocess.run(base, check=True, capture_output=True)
    return str(cert), str(clave)


def ejecutar(cfg: dict, https: bool = False) -> None:
    import uvicorn

    app = crear_app(cfg)
    host, puerto = cfg["app"]["host"], cfg["app"]["puerto"]
    ip = _ip_local()
    esquema = "https" if https else "http"
    ssl = {}
    if https:
        ssl["ssl_certfile"], ssl["ssl_keyfile"] = _certificado(ip)
    print(f"\n  App en la compu:      {esquema}://localhost:{puerto}")
    if ip and host in ("0.0.0.0", "::"):
        print(f"  Desde el celular:     {esquema}://{ip}:{puerto}  (misma red Wi-Fi)")
        if not https:
            print("  (por http el celular abre la cámara nativa; para la vista en vivo usá --https)")
    print()
    uvicorn.run(app, host=host, port=puerto, log_level="warning", **ssl)
