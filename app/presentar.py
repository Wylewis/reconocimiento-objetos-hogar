"""Modo presentación: un solo comando deja la app lista para la demo en vivo.

    ./presentar.command          (macOS / Linux; también con doble clic en Finder)
    presentar.bat                (Windows)
    python run.py presentar      (lo que ejecutan los dos anteriores)

1. Carga el modelo y hace un chequeo de funcionamiento: fotos de prueba de cada objeto
   (si las fotos propias están en data/fotos) y objetos ajenos que deben rechazarse.
2. Busca un puerto libre, levanta el servidor HTTPS y comprueba que responde.
3. Muestra la dirección para el celular con un código QR, abre la app en la compu
   y evita que la compu se suspenda mientras la app está abierta.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from src.config import RAIZ
from src.datos import cargar_imagen

from app.servidor import _certificado, _ip_local, crear_app

EXTENSIONES = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
# Objetos con más margen sobre el umbral en la prueba (confianza media 0,78 a 0,88) y ajenos
# que en la evaluación se rechazaron siempre. Llave y AirPods quedan más cerca del umbral.
ORDEN_DEMO = "Cereal → Zapatilla → Taza → objeto ajeno (botella, mouse o calculadora)"
AJENOS_CHEQUEO = ["cotidiano_botella", "cotidiano_mouse", "cotidiano_calculadora"]

VERDE, AMARILLO, ROJO, NEGRITA, FIN = "\033[32m", "\033[33m", "\033[31m", "\033[1m", "\033[0m"
OK, AVISO, MAL = f"{VERDE}✓{FIN}", f"{AMARILLO}!{FIN}", f"{ROJO}✗{FIN}"


def _fotos(carpeta: Path) -> list[Path]:
    if not carpeta.is_dir():
        return []
    return sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXTENSIONES)


def _repartidas(fotos: list[Path], n: int = 3) -> list[Path]:
    """n fotos repartidas a lo largo de la sesión (primera, del medio, última)."""
    if len(fotos) <= n:
        return fotos
    return [fotos[round(i * (len(fotos) - 1) / (n - 1))] for i in range(n)]


def _chequeo(rec) -> tuple[bool, str]:
    """Chequeo de funcionamiento (no es una evaluación: las métricas están en results/)."""
    partes, todo_bien = [], True
    for clase in rec.clases:
        fotos = _repartidas(_fotos(RAIZ / "data" / "fotos" / clase / "sesion3"))
        if not fotos:
            continue
        bien = 0
        for f in fotos:
            r = rec.predecir(cargar_imagen(f))
            bien += bool(r["reconocido"] and r["clase"] == clase)
        partes.append(f"{clase} {bien}/{len(fotos)}")
        todo_bien &= bien == len(fotos)
    if not partes:
        partes.append("fotos propias no incluidas en esta copia (se omiten)")
    ajenos = [f for c in AJENOS_CHEQUEO for f in _fotos(RAIZ / "data" / "desconocidos_externos" / c)[:1]]
    if ajenos:
        rechazados = sum(not rec.predecir(cargar_imagen(f))["reconocido"] for f in ajenos)
        partes.append(f"ajenos rechazados {rechazados}/{len(ajenos)}")
        todo_bien &= rechazados == len(ajenos)
    return todo_bien, " · ".join(partes)


def _puerto_libre(host: str, inicial: int) -> int:
    for p in range(inicial, inicial + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    raise SystemExit(f"No hay puertos libres entre {inicial} y {inicial + 19}: cerrá otras apps abiertas.")


def _mantener_despierta() -> bool:
    """Evita que la compu (y la pantalla) se suspendan mientras la app está abierta."""
    try:
        if platform.system() == "Darwin":
            subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        if platform.system() == "Windows":
            import ctypes

            # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED, vale mientras viva este hilo
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
            return True
    except Exception:  # noqa: BLE001 - es una comodidad: si falla, la app funciona igual
        pass
    return False


def _qr(texto: str) -> list[str]:
    """Código QR para la terminal, en negro sobre blanco aunque la terminal tenga fondo oscuro."""
    try:
        import qrcode
    except ImportError:
        return []
    qr = qrcode.QRCode(border=2, error_correction=qrcode.constants.ERROR_CORRECT_M)
    qr.add_data(texto)
    qr.make(fit=True)
    m = qr.get_matrix()
    if len(m) % 2:
        m.append([False] * len(m[0]))
    lineas = []
    for r in range(0, len(m), 2):  # cada carácter «▀» dibuja dos módulos: arriba y abajo
        lineas.append("".join(f"\033[{30 if a else 97};{40 if b else 107}m▀" for a, b in zip(m[r], m[r + 1])) + FIN)
    return lineas


def _consultar(url: str) -> dict:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE  # el certificado es autofirmado: solo se comprueba que responde
    with urllib.request.urlopen(url, context=ctx, timeout=10) as r:
        return json.loads(r.read())


def _al_arrancar(server, puerto: int, ip: str | None, lineas_previas: list[str], abrir: bool) -> None:
    inicio = time.time()
    while not server.started:
        if time.time() - inicio > 60 or server.should_exit:
            print(f"  {MAL} El servidor no arrancó. Revisá los mensajes de arriba.")
            return
        time.sleep(0.1)
    try:
        info = _consultar(f"https://127.0.0.1:{puerto}/api/info")
        estado = f"  {OK} Servidor HTTPS respondiendo en el puerto {puerto} ({len(info['productos'])} objetos)"
    except Exception as e:  # noqa: BLE001
        estado = f"  {MAL} El servidor no responde ({e}). Cerrá con Ctrl + C y volvé a ejecutar."

    local = f"https://localhost:{puerto}"
    celular = f"https://{ip}:{puerto}" if ip else None
    raya = "─" * 64
    print(f"\n  {raya}\n  {NEGRITA}«¿Qué es esto?» está listo para la demo{FIN}\n  {raya}")
    for linea in lineas_previas + [estado]:
        print(linea)
    print()
    if celular:
        print(f"  {NEGRITA}CELULAR{FIN} (conectado al mismo Wi-Fi que la compu): escaneá este QR")
        print(f"  con la cámara o escribí  {NEGRITA}{celular}{FIN}\n")
        for linea in _qr(celular):
            print("    " + linea)
        print("\n  Safari avisa «Esta conexión no es privada» porque el certificado es propio:")
        print("  Mostrar detalles → visitar este sitio web → Visitar sitio web. Después, permitir la cámara.")
        if platform.system() == "Windows":
            print("  Si Windows pregunta por el firewall, elegir «Redes privadas».")
    else:
        print(f"  {AVISO} La compu no está conectada a ninguna red: el celular no va a poder entrar.")
        print("    Conectá la compu al Wi-Fi (o al hotspot del celular) y volvé a ejecutar.")
    print(f"\n  {NEGRITA}COMPU{FIN}: {local}" + ("  (abierta en el navegador)" if abrir else ""))
    print("  Plan B: en la compu también funciona con la cámara web y con «Subir imagen».")
    print(f"\n  Demo: {ORDEN_DEMO}")
    print(f"  Para cerrar la app: {NEGRITA}Ctrl + C{FIN}\n  {raya}\n", flush=True)
    if abrir:
        webbrowser.open(local)


def presentar(cfg: dict, abrir_navegador: bool = True) -> None:
    import uvicorn

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if platform.system() == "Windows":
        os.system("")  # activa los colores ANSI en la consola de Windows

    print("\n  Preparando «¿Qué es esto?» para la presentación…", flush=True)
    t0 = time.time()
    app = crear_app(cfg)
    rec = app.state.reconocedor
    umbral = f"{rec.umbral:.3f}".replace(".", ",")
    lineas = [f"  {OK} Modelo cargado: {rec.descripcion()} · {rec.backend} {rec.variante or ''}".rstrip()
              + f" · umbral {umbral}"]
    bien, detalle = _chequeo(rec)
    lineas.append(f"  {OK if bien else AVISO} Autotest: {detalle}")
    if not bien:
        lineas.append("    (alguna foto de prueba no dio lo esperado: la app funciona, pero conviene revisar)")

    host = cfg["app"]["host"]
    puerto = _puerto_libre(host, int(cfg["app"]["puerto"]))
    if puerto != cfg["app"]["puerto"]:
        lineas.append(f"  {AVISO} El puerto {cfg['app']['puerto']} estaba ocupado (¿otra ventana con la app?): uso el {puerto}")
    ip = _ip_local()
    cert, clave = _certificado(ip)
    if _mantener_despierta():
        lineas.append(f"  {OK} La compu no se va a suspender mientras la app esté abierta")
    lineas.append(f"  {OK} Listo en {time.time() - t0:.1f} s".replace(".", ","))

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=puerto, log_level="warning",
                                           ssl_certfile=cert, ssl_keyfile=clave))
    threading.Thread(target=_al_arrancar, args=(server, puerto, ip, lineas, abrir_navegador), daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:  # uvicorn vuelve a lanzar el Ctrl + C después de cerrar ordenadamente
        pass
    print("\n  App cerrada. ¡Éxitos en la presentación!\n")
