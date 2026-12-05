"""Dataset: listado de fotos, división por sesiones (sin fuga), carga y preprocesamiento."""
from __future__ import annotations

import csv
import hashlib
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import DESCONOCIDO

try:  # fotos .HEIC de iPhone
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

SESION_UNICA = "_unica"
PREFIJO_EXTERNO = "ext/"  # sesión de las fotos de desconocidos externos: ext/<categoría>
# Toda foto se reduce primero a este lado máximo, IGUAL en entrenamiento, evaluación y app
# (evita diferencias de preprocesamiento entre lo que se mide y lo que ve el usuario).
LADO_TRABAJO = 512


@dataclass
class Foto:
    ruta: Path
    clase: str      # id del producto, o DESCONOCIDO
    sesion: str
    split: str = ""  # train | val | test


def orden_natural(texto: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", texto)]


# ---------------------------------------------------------------------------
# Listado y división
# ---------------------------------------------------------------------------

def listar_fotos(cfg: dict) -> tuple[list[Foto], list[str]]:
    """Recorre data/fotos/<clase>/<sesion>/*. Devuelve las fotos y la lista ordenada de clases."""
    raiz: Path = cfg["rutas"]["fotos"]
    if not raiz.exists():
        raise FileNotFoundError(f"No existe la carpeta de fotos: {raiz}")
    dir_desc = cfg["datos"]["carpeta_desconocidos"]
    exts = {e.lower() for e in cfg["datos"]["extensiones"]}

    fotos: list[Foto] = []
    clases: list[str] = []
    for d in sorted(raiz.iterdir(), key=lambda p: orden_natural(p.name)):
        if not d.is_dir() or d.name.startswith("."):
            continue
        es_desc = d.name == dir_desc
        if d.name.startswith("_") and not es_desc:
            continue  # carpetas auxiliares
        encontradas = [f for f in sorted(d.rglob("*"), key=lambda p: orden_natural(str(p)))
                       if f.is_file() and f.suffix.lower() in exts and not f.name.startswith(".")]
        for f in encontradas:
            rel = f.relative_to(d)
            sesion = rel.parts[0] if len(rel.parts) > 1 else SESION_UNICA
            fotos.append(Foto(f, DESCONOCIDO if es_desc else d.name, sesion))
        if encontradas and not es_desc:
            clases.append(d.name)

    # Desconocidos externos (Caltech-256): data/desconocidos_externos/<categoría>/*.jpg
    externos = cfg["rutas"].get("desconocidos_externos")
    if externos and Path(externos).exists():
        for d in sorted((x for x in Path(externos).iterdir() if x.is_dir()), key=lambda p: orden_natural(p.name)):
            for f in sorted(d.iterdir(), key=lambda p: orden_natural(p.name)):
                if f.is_file() and f.suffix.lower() in exts and not f.name.startswith("."):
                    fotos.append(Foto(f, DESCONOCIDO, PREFIJO_EXTERNO + d.name))
    return fotos, clases


def es_externo(f: Foto) -> bool:
    return f.sesion.startswith(PREFIJO_EXTERNO)


def origen_desconocido(f: Foto) -> str:
    """'propio', 'externo difícil' o 'externo cotidiano'."""
    if not es_externo(f):
        return "propio"
    return "externo difícil" if f.sesion[len(PREFIJO_EXTERNO):].startswith("dificil") else "externo cotidiano"


def _separar_fraccion(fotos: list[Foto], frac: float, rng: random.Random) -> tuple[list[Foto], list[Foto]]:
    fotos = fotos[:]
    rng.shuffle(fotos)
    n = max(1, round(len(fotos) * frac)) if len(fotos) > 1 else 0
    return fotos[:n], fotos[n:]


def asignar_splits(fotos: list[Foto], cfg: dict) -> list[str]:
    """Asigna train/val/test a cada foto. Devuelve avisos para mostrar al usuario."""
    sc = cfg["datos"]["split"]
    rng = random.Random(cfg["datos"]["semilla"])
    frac_val = sc.get("val_fraccion_si_faltan_sesiones", 0.2)
    avisos: list[str] = []

    por_clase: dict[str, list[Foto]] = defaultdict(list)
    for f in fotos:
        por_clase[f.clase].append(f)

    for clase, fs in por_clase.items():
        sesiones = sorted({f.sesion for f in fs}, key=orden_natural)

        if clase == DESCONOCIDO:
            # Desconocidos: no se entrenan; una parte elige el umbral (val) y otra mide el rechazo (test).
            # Externos: dentro de cada categoría se alternan las fotos (cada foto es un objeto distinto).
            por_cat: dict[str, list[Foto]] = defaultdict(list)
            for f in fs:
                if es_externo(f):
                    por_cat[f.sesion].append(f)
            for grupo in por_cat.values():
                for i, f in enumerate(sorted(grupo, key=lambda x: orden_natural(x.ruta.name))):
                    f.split = "val" if i % 2 == 0 else "test"
            # Propios: sesiones (u objetos) alternadas entre validación y prueba.
            propios = [f for f in fs if not es_externo(f)]
            ses_propias = sorted({f.sesion for f in propios}, key=orden_natural)
            if len(ses_propias) >= 2:
                destino = {s: ("val" if i % 2 == 0 else "test") for i, s in enumerate(ses_propias)}
                for f in propios:
                    f.split = destino[f.sesion]
            elif propios:
                val, test = _separar_fraccion(propios, 0.5, rng)
                for f in val:
                    f.split = "val"
                for f in test:
                    f.split = "test"
                avisos.append("Desconocidos propios: hay una sola sesión/carpeta; se dividió 50/50 al azar "
                              "entre validación y prueba. Mejor usar 2 subcarpetas con objetos distintos.")
            continue

        if sc.get("modo", "auto") == "manual":
            test_s, val_s = set(sc.get("test", [])), set(sc.get("val", []))
            for f in fs:
                f.split = "test" if f.sesion in test_s else "val" if f.sesion in val_s else "train"
        else:
            n = len(sesiones)
            if n >= 3:
                for f in fs:
                    f.split = ("test" if f.sesion == sesiones[-1]
                               else "val" if f.sesion == sesiones[-2] else "train")
            elif n == 2:
                for f in fs:
                    f.split = "test" if f.sesion == sesiones[-1] else "train"
            else:
                test, resto = _separar_fraccion(fs, 0.15, rng)
                for f in test:
                    f.split = "test"
                for f in resto:
                    f.split = "train"
                avisos.append(f"'{clase}': una sola sesión; la prueba se separó al azar dentro de la misma "
                              "sesión (POSIBLE FUGA DE DATOS). Separá las fotos en subcarpetas sesion1/2/3.")

        if not any(f.split == "val" for f in fs):
            train = [f for f in fs if f.split == "train"]
            val, _ = _separar_fraccion(train, frac_val, rng)
            for f in val:
                f.split = "val"
            if val and len(sesiones) >= 2:
                avisos.append(f"'{clase}': sin sesión propia de validación; se tomó el {frac_val:.0%} de "
                              "entrenamiento (la prueba sí es de otra sesión).")
    return avisos


def guardar_splits(fotos: list[Foto], ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ruta", "clase", "sesion", "split"])
        for x in fotos:
            w.writerow([str(x.ruta), x.clase, x.sesion, x.split])


def leer_splits(ruta: Path) -> list[Foto]:
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Corré primero: python run.py verificar")
    with open(ruta, encoding="utf-8") as f:
        return [Foto(Path(r["ruta"]), r["clase"], r["sesion"], r["split"]) for r in csv.DictReader(f)]


def clases_de(fotos: list[Foto]) -> list[str]:
    return sorted({f.clase for f in fotos if f.clase != DESCONOCIDO}, key=orden_natural)


def filtrar(fotos: list[Foto], split: str, conocidas: bool | None = None) -> list[Foto]:
    out = [f for f in fotos if f.split == split]
    if conocidas is True:
        out = [f for f in out if f.clase != DESCONOCIDO]
    elif conocidas is False:
        out = [f for f in out if f.clase == DESCONOCIDO]
    return out


def tabla_conteo(fotos: list[Foto]) -> list[dict]:
    """Conteo por clase y conjunto (para el informe). Los desconocidos se separan por origen."""
    def fila(nombre, fs, sesiones):
        c = Counter(f.split for f in fs)
        return {"clase": nombre, "train": c["train"], "val": c["val"], "test": c["test"],
                "total": len(fs), "sesiones": sesiones}

    filas = []
    for clase in clases_de(fotos):
        fs = [f for f in fotos if f.clase == clase]
        filas.append(fila(clase, fs, ", ".join(sorted({f.sesion for f in fs}, key=orden_natural))))
    desc = [f for f in fotos if f.clase == DESCONOCIDO]
    propios = [f for f in desc if not es_externo(f)]
    externos = [f for f in desc if es_externo(f)]
    if propios:
        filas.append(fila("(desconocidos propios)", propios,
                          ", ".join(sorted({f.sesion for f in propios}, key=orden_natural))))
    if externos:
        cats = {f.sesion for f in externos}
        filas.append(fila("(desconocidos externos, Caltech-256)", externos, f"{len(cats)} categorías"))
    return filas


def hash_archivo(ruta: Path) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Imágenes
# ---------------------------------------------------------------------------

def cargar_imagen(ruta, lado_max: int | None = LADO_TRABAJO) -> Image.Image:
    """Abre la foto respetando la orientación EXIF del celular y la reduce para acelerar."""
    img = Image.open(ruta)
    if lado_max and img.format == "JPEG":
        img.draft("RGB", (lado_max, lado_max))  # decodificación JPEG reducida (mucho más rápida)
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    if lado_max and max(img.size) > lado_max:
        img.thumbnail((lado_max, lado_max), Image.BILINEAR)
    return img


def recortar_centro(img: Image.Image, tam: int, recorte: float = 0.875) -> Image.Image:
    """Redimensiona el lado corto a tam/recorte y recorta el cuadrado central de tam x tam."""
    lado = max(tam, int(round(tam / recorte)))
    w, h = img.size
    escala = lado / min(w, h)
    nw, nh = max(tam, round(w * escala)), max(tam, round(h * escala))
    img = img.resize((nw, nh), Image.BILINEAR)
    x0, y0 = (nw - tam) // 2, (nh - tam) // 2
    return img.crop((x0, y0, x0 + tam, y0 + tam))


def a_tensor_np(img: Image.Image, media, std) -> np.ndarray:
    """PIL RGB -> arreglo (3, H, W) float32 normalizado (igual en entrenamiento, evaluación y app)."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(media, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def preprocesar(img: Image.Image, tam: int, recorte: float, media, std) -> np.ndarray:
    return a_tensor_np(recortar_centro(img, tam, recorte), media, std)
