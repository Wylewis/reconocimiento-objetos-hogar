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
    app.state.reconocedor = rec  # el modo presentación lo usa para el autotest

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


def _certificado_python(cert: Path, clave: Path, ip: str | None) -> None:
    """Alternativa sin openssl (por ejemplo, en Windows), con el paquete cryptography."""
    import datetime
    import ipaddress

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    nombre = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "reconocimiento-productos")])
    alt = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    if ip:
        alt.append(x509.IPAddress(ipaddress.ip_address(ip)))
    ahora = datetime.datetime.now(datetime.timezone.utc)
    c = (x509.CertificateBuilder().subject_name(nombre).issuer_name(nombre).public_key(k.public_key())
         .serial_number(x509.random_serial_number()).not_valid_before(ahora)
         .not_valid_after(ahora + datetime.timedelta(days=365))
         .add_extension(x509.SubjectAlternativeName(alt), critical=False).sign(k, hashes.SHA256()))
    clave.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                      serialization.NoEncryption()))
    cert.write_bytes(c.public_bytes(serialization.Encoding.PEM))


def _certificado(ip: str | None) -> tuple[str, str]:
    """Certificado autofirmado en certs/ (se genera una sola vez con openssl o, si no está, con cryptography)."""
    d = RAIZ / "certs"
    cert, clave = d / "cert.pem", d / "key.pem"
    if not cert.exists():
        d.mkdir(exist_ok=True)
        san = "subjectAltName=DNS:localhost,IP:127.0.0.1" + (f",IP:{ip}" if ip else "")
        base = ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
                "-keyout", str(clave), "-out", str(cert), "-subj", "/CN=reconocimiento-productos"]
        try:
            if subprocess.run(base + ["-addext", san], capture_output=True).returncode != 0:
                subprocess.run(base, check=True, capture_output=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            _certificado_python(cert, clave, ip)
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
