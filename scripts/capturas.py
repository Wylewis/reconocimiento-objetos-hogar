"""Capturas de pantalla de la app en tamaño de celular, para el informe y la presentación.

    uv pip install playwright && python -m playwright install chromium   (solo la primera vez)
    python scripts/capturas.py

Levanta la app en 127.0.0.1:8765, abre un Chromium sin ventana con tamaño de iPhone y una cámara
simulada (que "filma" una foto de prueba), y guarda las pantallas en docs/figuras/app_*.png.
Las fotos usadas son del conjunto de PRUEBA (sesión 3) y de los objetos ajenos de prueba.
"""
from __future__ import annotations

import io
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from PIL import Image, ImageOps  # noqa: E402

SALIDA = RAIZ / "docs" / "figuras"
PUERTO = 8765


def _servidor():
    import uvicorn

    from app.servidor import crear_app
    from src.config import cargar_config

    uvicorn.run(crear_app(cargar_config()), host="127.0.0.1", port=PUERTO, log_level="warning")


def _esperar_puerto(seg=60):
    t0 = time.time()
    while time.time() - t0 < seg:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", PUERTO)) == 0:
                return
        time.sleep(0.3)
    raise RuntimeError("La app no arrancó")


def _video_simulado(foto: Path, destino: Path, cuadros=30):
    """MJPEG (cuadros JPEG concatenados) que Chromium usa como cámara."""
    im = ImageOps.exif_transpose(Image.open(foto)).convert("RGB")
    im = ImageOps.fit(im, (960, 1280))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    destino.write_bytes(buf.getvalue() * cuadros)


def _prueba(clase: str, n: int = 0) -> Path:
    fs = sorted((RAIZ / "data" / "fotos" / clase / "sesion3").glob("*.[jJ][pP][gG]"))
    return fs[n]


def main():
    from playwright.sync_api import sync_playwright

    SALIDA.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=_servidor, daemon=True).start()
    _esperar_puerto()

    tmp = Path(tempfile.mkdtemp())
    video = tmp / "camara.mjpeg"
    _video_simulado(_prueba("Taza", 5), video)
    externos = RAIZ / "data" / "desconocidos_externos"
    casos = [
        ("app_reconocido_taza", _prueba("Taza", 5)),
        ("app_reconocido_cereal", _prueba("Cereal", 3)),
        ("app_reconocido_llave", _prueba("Llave", 4)),
        ("app_reconocido_airpods", _prueba("Airpods", 6)),
        ("app_reconocido_zapatilla", _prueba("Zapatilla", 2)),
        ("app_no_reconocido", externos / "cotidiano_mouse" / "mouse_02.jpg"),
        ("app_no_reconocido_taza_ajena", externos / "dificil_taza" / "taza_02.jpg"),
    ]

    with sync_playwright() as p:
        nav = p.chromium.launch(args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                                      f"--use-file-for-fake-video-capture={video}"])
        ctx = nav.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=3, is_mobile=True,
                              has_touch=True, permissions=["camera"], locale="es-AR")
        pag = ctx.new_page()
        pag.goto(f"http://127.0.0.1:{PUERTO}/")
        pag.wait_for_function("document.querySelector('#video').videoWidth > 0", timeout=20000)
        pag.wait_for_timeout(1200)
        pag.screenshot(path=str(SALIDA / "app_camara.png"))
        print("app_camara.png")

        pag.click("#btn-productos")
        pag.wait_for_timeout(400)
        pag.screenshot(path=str(SALIDA / "app_productos.png"))
        pag.keyboard.press("Escape")

        latencias = []
        for nombre, foto in casos:
            pag.set_input_files("#subir", str(foto))
            pag.wait_for_selector("#vista-resultado:not([hidden])", timeout=20000)
            pag.wait_for_timeout(700)  # animación de la barra de confianza
            if nombre == "app_reconocido_cereal":
                pag.click("details.detalle summary")
                pag.wait_for_timeout(200)
            pag.screenshot(path=str(SALIDA / f"{nombre}.png"), full_page=True)
            texto = pag.inner_text("#vista-resultado")
            latencias.append(pag.inner_text("#latencia"))
            print(f"{nombre}.png  ->  {texto.splitlines()[0:3]}")
            pag.click("#btn-otro")
            pag.wait_for_selector("#vista-camara:not([hidden])")
            pag.wait_for_timeout(300)
        pag.screenshot(path=str(SALIDA / "app_retorno.png"))
        print("app_retorno.png")
        print("\n".join(x for x in latencias if x))
        nav.close()


if __name__ == "__main__":
    main()
