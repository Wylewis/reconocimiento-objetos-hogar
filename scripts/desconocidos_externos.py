"""Extrae objetos ajenos ("desconocidos") de Caltech-256 para calibrar y evaluar el rechazo.

Uso:
    python scripts/desconocidos_externos.py                   # descarga el split de prueba (~120 MB)
    python scripts/desconocidos_externos.py --parquet ruta.parquet

Fuente: Griffin, Holub & Perona (2007), Caltech-256 Object Category Dataset, CaltechDATA,
https://doi.org/10.22002/D1.20087 (CC BY 4.0). Copia en Hugging Face: ilee0022/Caltech-256.

Estas imágenes NO se usan para entrenar: solo como objetos fuera de los 5 productos
(mitad para elegir el umbral en validación y mitad para medir la tasa de rechazo en prueba).
"""
from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
URL = "https://huggingface.co/datasets/ilee0022/Caltech-256/resolve/main/data/test-00000-of-00001.parquet"

# Negativos difíciles: se parecen a los productos del proyecto
DIFICILES = {
    "coffee-mug": "taza", "beer-mug": "jarro", "teapot": "tetera",          # vs. Taza
    "sneaker": "zapatilla", "tennis-shoes": "zapatilla_tenis",              # vs. Zapatilla
    "head-phones": "auriculares",                                          # vs. AirPods
    "cereal-box": "caja_cereal",                                           # vs. Cereal
    "swiss-army-knife": "navaja", "ipod": "ipod",                          # vs. Llave (objeto chico de mano)
}
# Objetos cotidianos del hogar
COTIDIANOS = {
    "computer-mouse": "mouse", "computer-keyboard": "teclado", "calculator": "calculadora",
    "soda-can": "lata_gaseosa", "wine-bottle": "botella", "spoon": "cuchara", "frying-pan": "sarten",
    "toaster": "tostadora", "socks": "medias", "eyeglasses": "anteojos", "watch-101": "reloj",
    "flashlight": "linterna", "lightbulb": "lamparita", "umbrella-101": "paraguas",
    "teddy-bear": "peluche", "cd": "cd",
}
MAX_POR_CATEGORIA = 10
# Revisadas a mano: se excluyen porque muestran personas identificables (privacidad, criterio C9)
EXCLUIR = {"lata_gaseosa_01", "auriculares_02", "tetera_03", "paraguas_02", "zapatilla_tenis_08"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", help="parquet ya descargado (si no, se descarga)")
    ap.add_argument("--destino", default=str(RAIZ / "data" / "desconocidos_externos"))
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from PIL import Image

    ruta = Path(args.parquet) if args.parquet else RAIZ / "data" / "_caltech256_test.parquet"
    if not ruta.exists():
        print(f"Descargando {URL} ...")
        urllib.request.urlretrieve(URL, ruta)
    tabla = pq.read_table(ruta, columns=["image", "text"]).to_pylist()

    destino = Path(args.destino)
    elegidas = {**{k: ("dificil", v) for k, v in DIFICILES.items()},
                **{k: ("cotidiano", v) for k, v in COTIDIANOS.items()}}
    contador: dict[str, int] = {}
    for fila in tabla:
        cat = fila["text"]
        if cat not in elegidas or contador.get(cat, 0) >= MAX_POR_CATEGORIA:
            continue
        grupo, nombre = elegidas[cat]
        img = Image.open(io.BytesIO(fila["image"]["bytes"])).convert("RGB")
        if min(img.size) < 120:  # descarta miniaturas
            continue
        contador[cat] = contador.get(cat, 0) + 1
        archivo = f"{nombre}_{contador[cat]:02d}"
        if archivo in EXCLUIR:
            continue
        d = destino / f"{grupo}_{nombre}"
        d.mkdir(parents=True, exist_ok=True)
        img.save(d / f"{archivo}.jpg", quality=92)
    total = sum(1 for _ in destino.rglob("*.jpg"))
    print(f"{total} imágenes en {len(contador)} categorías -> {destino}")
    for cat, n in sorted(contador.items()):
        print(f"  {elegidas[cat][0]:9s} {cat:20s} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
