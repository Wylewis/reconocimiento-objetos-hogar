"""`python run.py verificar`: revisa fotos y fichas, divide por sesiones y genera la tabla de conteo."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict

from PIL import Image

from .config import DESCONOCIDO, cargar_fichas, dir_resultados, guardar_json
from .datos import (asignar_splits, cargar_imagen, es_externo, guardar_splits, hash_archivo, listar_fotos,
                    tabla_conteo)


def _tabla_md(filas: list[dict]) -> str:
    lineas = ["| Producto | Entrenamiento | Validación | Prueba | Total | Sesiones |",
              "|---|---:|---:|---:|---:|---|"]
    for f in filas:
        lineas.append(f"| {f['clase']} | {f['train']} | {f['val']} | {f['test']} | {f['total']} | {f['sesiones']} |")
    return "\n".join(lineas)


def verificar(cfg: dict) -> bool:
    fotos, clases = listar_fotos(cfg)
    errores: list[str] = []
    avisos: list[str] = []

    if not clases:
        print(f"\n✗ No hay fotos en {cfg['rutas']['fotos']}. Ver docs/protocolo_captura.md\n")
        return False

    # 1) Fotos legibles y dispositivos usados
    legibles, dispositivos = [], Counter()
    for f in fotos:
        try:
            img = Image.open(f.ruta)
            modelo = img.getexif().get(0x0110)
            dispositivos[str(modelo).strip() if modelo else "desconocido"] += 1
            cargar_imagen(f.ruta, lado_max=128)
            legibles.append(f)
        except Exception as e:  # noqa: BLE001
            errores.append(f"No se pudo abrir {f.ruta}: {e}")
    fotos = legibles

    # 2) División por sesiones
    avisos += asignar_splits(fotos, cfg)

    # 3) Fotos idénticas en conjuntos distintos (fuga de datos)
    por_hash = defaultdict(list)
    for f in fotos:
        por_hash[hash_archivo(f.ruta)].append(f)
    for grupo in por_hash.values():
        if len({g.split for g in grupo}) > 1:
            errores.append("Foto duplicada en conjuntos distintos (fuga): "
                           + ", ".join(f"{g.ruta.name}[{g.split}]" for g in grupo))

    # 4) Requisitos del enunciado
    minimo = cfg["datos"]["minimo_recomendado_por_producto"]
    if len(clases) < 5:
        avisos.append(f"R1: hay {len(clases)} productos; el enunciado pide al menos 5.")
    for clase in clases:
        fs = [f for f in fotos if f.clase == clase]
        for s in ("train", "val", "test"):
            if not any(f.split == s for f in fs):
                errores.append(f"'{clase}' no tiene fotos de {s}.")
        if len(fs) < minimo:
            avisos.append(f"'{clase}': {len(fs)} fotos (se recomiendan >= {minimo}).")
    desc = [f for f in fotos if f.clase == DESCONOCIDO]
    if not desc:
        avisos.append("No hay desconocidos (ni propios ni externos): el umbral se fijará por percentil y no se "
                      "podrá medir la tasa de rechazo de objetos ajenos (la pide C7).")
    elif not any(not es_externo(f) for f in desc):
        avisos.append(f"Sin desconocidos propios en _desconocidos/: se usan {len(desc)} externos (Caltech-256). "
                      "Sumar fotos propias de objetos ajenos mejora la calibración del umbral.")

    # 5) Fichas
    try:
        fichas = cargar_fichas(cfg)["productos"]
        for clase in clases:
            if clase not in fichas:
                avisos.append(f"FICHAS: falta la ficha de '{clase}' en {cfg['rutas']['fichas'].name}.")
            elif len(fichas[clase].get("campos", {})) < 3:
                avisos.append(f"FICHAS: '{clase}' tiene menos de 3 campos (R4).")
            elif any("COMPLETAR" in str(v) for v in fichas[clase]["campos"].values()):
                avisos.append(f"FICHAS: '{clase}' todavía tiene campos sin completar.")
        for pid in fichas:
            if pid not in clases:
                avisos.append(f"FICHAS: la ficha '{pid}' no tiene carpeta de fotos.")
    except FileNotFoundError:
        avisos.append(f"FICHAS: no existe {cfg['rutas']['fichas']}.")

    # 6) Guardar división y tabla de conteo
    guardar_splits(fotos, cfg["rutas"]["splits"])
    filas = tabla_conteo(fotos)
    res = dir_resultados(cfg)
    with open(res / "dataset_conteo.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["clase", "train", "val", "test", "total", "sesiones"])
        w.writeheader()
        w.writerows(filas)
    tabla = _tabla_md(filas)
    (res / "dataset_conteo.md").write_text(tabla + "\n", encoding="utf-8")
    guardar_json({"clases": clases, "dispositivos": dict(dispositivos), "avisos": avisos,
                  "errores": errores, "total_fotos": len(fotos)}, res / "dataset_resumen.json")

    print("\n" + tabla + "\n")
    print("Dispositivos (EXIF):", ", ".join(f"{k} ({v})" for k, v in dispositivos.most_common()))
    for a in avisos:
        print("  ⚠", a)
    for e in errores:
        print("  ✗", e)
    print(f"\nDivisión guardada en {cfg['rutas']['splits']}")
    print("✓ Dataset listo para entrenar." if not errores else "✗ Corregí los errores antes de entrenar.")
    return not errores
