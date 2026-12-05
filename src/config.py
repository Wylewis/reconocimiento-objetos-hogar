"""Carga de la configuración y utilidades comunes."""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent.parent
DESCONOCIDO = "_desconocido"          # etiqueta interna de los objetos fuera de los productos
NO_RECONOCIDO = "no_reconocido"       # salida del sistema cuando la confianza no supera el umbral


def cargar_config(ruta: str | os.PathLike | None = None) -> dict:
    """Lee config.yaml (o la ruta indicada / variable PROYECTO_CONFIG) y resuelve las rutas."""
    ruta = Path(ruta or os.environ.get("PROYECTO_CONFIG") or RAIZ / "config.yaml").resolve()
    with open(ruta, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = ruta.parent
    for clave, valor in cfg["rutas"].items():
        p = Path(valor).expanduser()
        cfg["rutas"][clave] = p if p.is_absolute() else (base / p).resolve()
    cfg["_ruta_config"] = ruta
    return cfg


def dir_modelo(cfg: dict, tipo: str) -> Path:
    """Carpeta de artefactos de un modelo ('embeddings' o 'clasificador')."""
    return cfg["rutas"]["modelos"] / tipo


def dir_resultados(cfg: dict) -> Path:
    d = cfg["rutas"]["resultados"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def dispositivo():
    """GPU de Apple (MPS), CUDA o CPU, en ese orden de preferencia disponible."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def guardar_json(datos, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)


def leer_json(ruta: Path):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def cargar_fichas(cfg: dict) -> dict:
    """Devuelve {'entorno': ..., 'productos': {id: ficha}} a partir de fichas/productos.json."""
    datos = leer_json(cfg["rutas"]["fichas"])
    productos = {p["id"]: p for p in datos.get("productos", [])}
    return {"entorno": datos.get("entorno", ""), "descripcion": datos.get("descripcion_entorno", ""),
            "productos": productos}


NOMBRES_VARIANTES = {("embeddings", "knn"): "DINOv2 + kNN", ("embeddings", "prototipo"): "DINOv2 + prototipo",
                     ("clasificador", "softmax"): "MobileNetV3 fine-tuning"}


def elegir_modelo_app(cfg: dict) -> tuple[str, str | None, str]:
    """(tipo, metodo, nombre) del modelo que usa la app.

    modelo_app = 'auto' elige la variante con mayor J en VALIDACIÓN (nunca mira la prueba);
    ante empate gana la primera en el orden embeddings-kNN, embeddings-prototipo, clasificador.
    """
    pedido = cfg.get("modelo_app", "auto")
    if pedido == "embeddings":
        m = cfg["embeddings"]["metodo"]
        return "embeddings", m, NOMBRES_VARIANTES[("embeddings", m)]
    if pedido == "clasificador":
        return "clasificador", None, NOMBRES_VARIANTES[("clasificador", "softmax")]
    candidatos = []
    for tipo, metodos in (("embeddings", ("knn", "prototipo")), ("clasificador", ("softmax",))):
        ruta = dir_modelo(cfg, tipo) / "meta.json"
        if not ruta.exists():
            continue
        cal = leer_json(ruta).get("calibracion", {})
        for m in metodos:
            info = cal.get(m, {})
            puntaje = info.get("J") if info.get("J") is not None else info.get("tasa_conocidos_ok", 0)
            candidatos.append((puntaje or 0, -len(candidatos), tipo, m))
    if not candidatos:
        raise FileNotFoundError("No hay modelos entrenados. Corré: python run.py todo")
    _, _, tipo, m = max(candidatos)
    return tipo, (None if tipo == "clasificador" else m), NOMBRES_VARIANTES[(tipo, m)]
