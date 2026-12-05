"""`python run.py evaluar`: métricas en el conjunto de PRUEBA (sesión nunca vista), robustez,
análisis de errores, comparación con la línea base y resumen en Markdown para el informe."""
from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score

from .config import (DESCONOCIDO, NO_RECONOCIDO, cargar_fichas, dir_modelo, dir_resultados, elegir_modelo_app,
                     guardar_json, leer_json)
from .datos import (cargar_imagen, clases_de, filtrar, leer_splits, orden_natural, origen_desconocido,
                    recortar_centro)
from .graficos import barras_agrupadas, distribucion_confianza, grilla_errores, matriz_confusion
from .reconocedor import Reconocedor

# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------


def metricas(P: np.ndarray, y: np.ndarray, tau: float, n_clases: int) -> dict:
    pred, conf = P.argmax(1), P.max(1)
    con = y >= 0
    hay_desc = bool((~con).any())
    acepta = conf >= tau
    dec = np.where(acepta, pred, n_clases)          # n_clases = "no reconocido"
    verdad = np.where(con, y, n_clases)             # un desconocido DEBE terminar en "no reconocido"
    etiquetas_sis = list(range(n_clases + (1 if hay_desc else 0)))
    m = {
        "n_conocidos": int(con.sum()), "n_desconocidos": int((~con).sum()), "umbral": float(tau),
        # Clasificación cerrada (sin umbral): ¿la red elige el producto correcto entre los 5?
        "exactitud_cerrada": float((pred[con] == y[con]).mean()),
        "f1_macro_cerrada": float(f1_score(y[con], pred[con], average="macro", labels=list(range(n_clases)),
                                           zero_division=0)),
        # Sistema completo (con umbral): lo que ve el usuario en la app
        "exactitud_sistema_conocidos": float((dec[con] == y[con]).mean()),
        "falso_rechazo": float((~acepta[con]).mean()),
        "error_aceptado": float((acepta[con] & (pred[con] != y[con])).mean()),
        "rechazo_desconocidos": float((~acepta[~con]).mean()) if hay_desc else None,
        "exactitud_sistema_global": float((dec == verdad).mean()),
        "f1_macro_sistema": float(f1_score(verdad, dec, average="macro", labels=etiquetas_sis, zero_division=0)),
        "cm_cerrada": confusion_matrix(y[con], pred[con], labels=list(range(n_clases))).tolist(),
        "cm_sistema": confusion_matrix(verdad, dec, labels=list(range(n_clases + 1))).tolist(),
    }
    pr, rc, f1, sop = precision_recall_fscore_support(verdad, dec, labels=list(range(n_clases)), zero_division=0)
    m["por_clase"] = [{"precision": float(a), "recall": float(b), "f1": float(c), "soporte": int(d)}
                      for a, b, c, d in zip(pr, rc, f1, sop)]
    return m


# ---------------------------------------------------------------------------
# Perturbaciones para la prueba de robustez
# ---------------------------------------------------------------------------

def _oclusion(img: Image.Image, frac: float, rng: random.Random) -> Image.Image:
    img = img.copy()
    w, h = img.size
    lado_w, lado_h = int(w * frac ** 0.5), int(h * frac ** 0.5)
    x0, y0 = rng.randint(w // 6, w - lado_w - w // 6), rng.randint(h // 6, h - lado_h - h // 6)
    ImageDraw.Draw(img).rectangle([x0, y0, x0 + lado_w, y0 + lado_h], fill=(120, 120, 120))
    return img


def _ruido(img: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    a = np.asarray(img, dtype=np.float32) + rng.normal(0, sigma, (img.size[1], img.size[0], 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def perturbaciones(semilla: int):
    rng, nrng = random.Random(semilla), np.random.default_rng(semilla)
    return {
        "original": lambda im: im,
        "poca luz": lambda im: ImageEnhance.Brightness(im).enhance(0.35),
        "sobreexposición": lambda im: ImageEnhance.Brightness(im).enhance(1.8),
        "desenfoque": lambda im: im.filter(ImageFilter.GaussianBlur(radius=max(im.size) / 170)),
        "oclusión 25 %": lambda im: _oclusion(im, 0.25, rng),
        "rotación 30°": lambda im: im.rotate(30, fillcolor=(120, 120, 120)),
        "ruido": lambda im: _ruido(im, 25, nrng),
        "baja resolución": lambda im: im.resize((64, int(64 * im.size[1] / im.size[0]))).resize(im.size),
    }


def recortes_fondo(imgs, frac: float = 0.28) -> list[Image.Image]:
    """Esquinas de las fotos de prueba: mesa/pared sin el producto (el producto va centrado en el recuadro guía).

    Simula al usuario apuntando la cámara a una zona vacía: la app debería responder "no reconocido".
    """
    out = []
    for im in imgs:
        w, h = im.size
        cw, ch = int(w * frac), int(h * frac)
        for x0, y0 in ((0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch)):
            out.append(im.crop((x0, y0, x0 + cw, y0 + ch)))
    return out


def _rechazo_por_origen(test, conf: np.ndarray, tau: float) -> dict:
    grupos: dict[str, list[int]] = {}
    for i, f in enumerate(test):
        if f.clase == DESCONOCIDO:
            grupos.setdefault(origen_desconocido(f), []).append(i)
    return {g: {"n": len(ix), "rechazo": float((conf[ix] < tau).mean())} for g, ix in sorted(grupos.items())}


# ---------------------------------------------------------------------------

def _variantes(cfg):
    v = []
    if (dir_modelo(cfg, "embeddings") / "meta.json").exists():
        v += [("DINOv2 + kNN", "embeddings", "knn"), ("DINOv2 + prototipo", "embeddings", "prototipo")]
    if (dir_modelo(cfg, "clasificador") / "meta.json").exists():
        v.append(("MobileNetV3 fine-tuning", "clasificador", None))
    return v


def _nombre_app(cfg) -> str:
    return elegir_modelo_app(cfg)[2]


def _pct(x):
    return "—" if x is None else f"{100 * x:.1f} %"


def _nombre(clases, fichas):
    return [fichas.get(c, {}).get("nombre", c) for c in clases]


def evaluar(cfg):
    fotos = leer_splits(cfg["rutas"]["splits"])
    clases = clases_de(fotos)
    try:
        fichas = cargar_fichas(cfg)["productos"]
    except FileNotFoundError:
        fichas = {}
    test = filtrar(fotos, "test")
    imgs = [cargar_imagen(f.ruta) for f in test]
    y = np.array([clases.index(f.clase) if f.clase != DESCONOCIDO else -1 for f in test])
    con = y >= 0
    res = dir_resultados(cfg)
    backend = cfg["app"]["backend"]
    nombres = _nombre(clases, fichas)
    app = _nombre_app(cfg)
    print(f"\nPrueba: {int(con.sum())} fotos de productos + {int((~con).sum())} desconocidos "
          f"(sesiones no usadas en entrenamiento)")

    resultados, recs, puntajes = {}, {}, {}
    for nombre, tipo, metodo in _variantes(cfg):
        rec = Reconocedor(dir_modelo(cfg, tipo), backend=backend, metodo=metodo)
        P = rec.puntajes_imagenes(imgs)
        m = metricas(P, y, rec.umbral, len(clases))
        m["modelo"], m["backend"] = rec.descripcion(), f"{rec.backend} {rec.variante or ''}".strip()
        lat = rec.meta.get("exportacion", {}).get("latencia_cpu", {})
        clave_lat = f"ONNX {(rec.variante or 'fp32').upper()}" if rec.backend == "onnx" else "PyTorch CPU"
        m["latencia_ms"] = lat.get(clave_lat, {}).get("mediana_ms")
        conf_v = P.max(1)
        # AUROC: qué tan bien separa la confianza a los productos (1) de los objetos ajenos (0), sin depender del umbral
        m["auroc_desconocidos"] = (float(roc_auc_score(con.astype(int), conf_v))
                                   if con.any() and (~con).any() else None)
        m["rechazo_por_origen"] = _rechazo_por_origen(test, conf_v, rec.umbral)
        resultados[nombre], recs[nombre], puntajes[nombre] = m, rec, P
        slug = nombre.lower().replace(" + ", "_").replace(" ", "_")
        filas = nombres + (["(desconocido)"] if (~con).any() else [])
        cm = np.array(m["cm_sistema"])[: len(filas)]
        matriz_confusion(cm, filas, nombres + ["no reconocido"], f"{nombre} — prueba (con umbral)",
                         res / f"confusion_{slug}.png")
        matriz_confusion(np.array(m["cm_cerrada"]), nombres, nombres, f"{nombre} — prueba (sin umbral)",
                         res / f"confusion_cerrada_{slug}.png")
        pred, conf = P.argmax(1), P.max(1)
        distribucion_confianza(conf[con & (pred == y)], conf[con & (pred != y)], conf[~con], rec.umbral,
                               [(t, *_tasas(conf, pred, y, t)) for t in np.linspace(conf.min(), conf.max(), 200)],
                               f"{nombre} — prueba", res / f"confianza_prueba_{slug}.png")
        print(f"  {nombre:26s} exactitud {_pct(m['exactitud_cerrada'])} | F1 macro {_pct(m['f1_macro_cerrada'])} | "
              f"sistema {_pct(m['exactitud_sistema_conocidos'])} | rechazo desconocidos "
              f"{_pct(m['rechazo_desconocidos'])}")

    # Análisis de errores (modelo de la app y línea base)
    for nombre in [n for n in (app, "MobileNetV3 fine-tuning") if n in recs]:
        rec, P = recs[nombre], puntajes[nombre]
        pred, conf = P.argmax(1), P.max(1)
        items = []
        for i, f in enumerate(test):
            acepta = conf[i] >= rec.umbral
            real = nombres[y[i]] if y[i] >= 0 else "(desconocido)"
            salida = nombres[pred[i]] if acepta else NO_RECONOCIDO.replace("_", " ")
            if (y[i] >= 0 and (not acepta or pred[i] != y[i])) or (y[i] < 0 and acepta):
                items.append((recortar_centro(imgs[i], rec.tam, rec.recorte),
                              f"real: {real}\napp: {salida}\nconf {conf[i]:.2f} (umbral {rec.umbral:.2f})\n{f.ruta.name}"))
        resultados[nombre]["n_errores"] = len(items)
        resultados[nombre]["desconocidos_aceptados"] = [
            {"archivo": f.ruta.name, "categoria": f.sesion.split("/")[-1], "predicho": nombres[pred[i]],
             "confianza": round(float(conf[i]), 3)}
            for i, f in enumerate(test) if y[i] < 0 and conf[i] >= rec.umbral]
        grilla_errores(items[:16], res / f"errores_{nombre.lower().replace(' + ', '_').replace(' ', '_')}.png")

    # Robustez ante perturbaciones sintéticas (sólo productos conocidos)
    robustez, robustez_mal = {}, {}
    idx = np.where(con)[0]
    for nombre in [n for n in (app, "MobileNetV3 fine-tuning") if n in recs]:
        rec = recs[nombre]
        robustez[nombre], robustez_mal[nombre] = {}, {}
        for pert, fn in perturbaciones(cfg["datos"]["semilla"]).items():
            P = rec.puntajes_imagenes([fn(imgs[i]) for i in idx])
            acepta = P.max(1) >= rec.umbral
            robustez[nombre][pert] = float((acepta & (P.argmax(1) == y[idx])).mean())
            # Lo peligroso no es rechazar sino aceptar con el producto equivocado (ficha incorrecta)
            robustez_mal[nombre][pert] = float((acepta & (P.argmax(1) != y[idx])).mean())
    if robustez:
        barras_agrupadas(robustez, "Robustez: productos reconocidos correctamente (con umbral)", "exactitud",
                         res / "robustez.png")

    # Fondo sin producto: esquinas de las fotos de prueba (deberían rechazarse)
    fondo = {}
    if con.any():
        recortes = recortes_fondo([imgs[i] for i in np.where(con)[0]])
        for nombre in [n for n in (app, "MobileNetV3 fine-tuning") if n in recs]:
            rec = recs[nombre]
            P = rec.puntajes_imagenes(recortes)
            fondo[nombre] = {"n": len(recortes), "rechazo": float((P.max(1) < rec.umbral).mean())}

    # Condiciones reales opcionales: data/condiciones/<condicion>/<producto>/*.jpg
    condiciones = {}
    raiz_c = cfg["rutas"]["condiciones"]
    if raiz_c.exists():
        exts = {e.lower() for e in cfg["datos"]["extensiones"]}
        for dc in sorted([d for d in raiz_c.iterdir() if d.is_dir()], key=lambda p: orden_natural(p.name)):
            muestras = [(f, clases.index(d.name) if d.name in clases else -1)
                        for d in dc.iterdir() if d.is_dir() for f in d.rglob("*") if f.suffix.lower() in exts]
            if not muestras:
                continue
            ims = [cargar_imagen(f) for f, _ in muestras]
            yc = np.array([c for _, c in muestras])
            condiciones[dc.name] = {"n": len(muestras)}
            for nombre in [n for n in (app, "MobileNetV3 fine-tuning") if n in recs]:
                rec = recs[nombre]
                P = rec.puntajes_imagenes(ims)
                dec = np.where(P.max(1) >= rec.umbral, P.argmax(1), -1)
                condiciones[dc.name][nombre] = float((dec == yc).mean())

    lat = leer_json(res / "latencia.json") if (res / "latencia.json").exists() else {}
    guardar_json({"clases": clases, "nombres": nombres, "modelo_app": app, "resultados": resultados,
                  "robustez": robustez, "robustez_aceptado_mal": robustez_mal, "fondo_sin_producto": fondo, "condiciones_reales": condiciones,
                  "latencia": lat},
                 res / "metricas.json")
    _resumen_md(cfg, clases, nombres, app, resultados, robustez, condiciones, lat, fondo, robustez_mal)
    print(f"\n✓ Resultados en {res}/ (metricas.json, resumen.md y figuras)")
    return resultados


def _tasas(conf, pred, y, t):
    con = y >= 0
    acepta = conf >= t
    ok = float((acepta & (pred == y))[con].mean()) if con.any() else float("nan")
    rech = float((~acepta)[~con].mean()) if (~con).any() else float("nan")
    return ok, rech


def _resumen_md(cfg, clases, nombres, app, resultados, robustez, condiciones, lat, fondo=None, robustez_mal=None):
    res = dir_resultados(cfg)
    L = ["# Resumen de resultados (generado automáticamente)\n"]
    if (res / "dataset_conteo.md").exists():
        L += ["## Dataset\n", (res / "dataset_conteo.md").read_text(encoding="utf-8"), ""]
    L += ["## Comparación de modelos (conjunto de prueba)\n",
          "| Modelo | Exactitud (sin umbral) | F1 macro (sin umbral) | Exactitud sistema (conocidos) | "
          "F1 macro sistema | Rechazo de desconocidos | AUROC | Falso rechazo | Umbral | Latencia CPU |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, m in resultados.items():
        marca = " **(app)**" if n == app else ""
        latencia = f"{m['latencia_ms']:.0f} ms" if m.get("latencia_ms") else "—"
        L.append(f"| {n}{marca} | {_pct(m['exactitud_cerrada'])} | {_pct(m['f1_macro_cerrada'])} | "
                 f"{_pct(m['exactitud_sistema_conocidos'])} | {_pct(m['f1_macro_sistema'])} | "
                 f"{_pct(m['rechazo_desconocidos'])} | "
                 f"{'—' if m.get('auroc_desconocidos') is None else format(m['auroc_desconocidos'], '.3f')} | "
                 f"{_pct(m['falso_rechazo'])} | {m['umbral']:.3f} | {latencia} |")
    origenes = sorted({g for m in resultados.values() for g in m.get("rechazo_por_origen", {})})
    if origenes:
        L += ["", "## Rechazo de objetos desconocidos según su origen (prueba)\n",
              "| Modelo | " + " | ".join(f"{g} (n={next(m['rechazo_por_origen'][g]['n'] for m in resultados.values() if g in m['rechazo_por_origen'])})" for g in origenes) + " |",
              "|---|" + "---:|" * len(origenes)]
        for n, m in resultados.items():
            L.append(f"| {n} | " + " | ".join(_pct(m['rechazo_por_origen'].get(g, {}).get('rechazo')) for g in origenes) + " |")
    if fondo:
        L += ["", "## Fondo sin producto (esquinas de las fotos de prueba; se espera «no reconocido»)\n",
              "| Modelo | Recortes | Rechazados |", "|---|---:|---:|"]
        for n, d in fondo.items():
            L.append(f"| {n} | {d['n']} | {_pct(d['rechazo'])} |")
    if app in resultados and resultados[app].get("desconocidos_aceptados") is not None:
        acept = resultados[app]["desconocidos_aceptados"]
        L += ["", f"## Objetos ajenos aceptados por error — {app} ({len(acept)})\n"]
        if acept:
            L += ["| Archivo | Categoría | Confundido con | Confianza |", "|---|---|---|---:|"]
            L += [f"| {a['archivo']} | {a['categoria']} | {a['predicho']} | {a['confianza']:.3f} |" for a in acept]
        else:
            L.append("Ninguno.")
    if app in resultados:
        L += ["", f"## Métricas por producto — {app} (con umbral)\n",
              "| Producto | Precisión | Recall | F1 | Fotos |", "|---|---:|---:|---:|---:|"]
        for nom, pc in zip(nombres, resultados[app]["por_clase"]):
            L.append(f"| {nom} | {_pct(pc['precision'])} | {_pct(pc['recall'])} | {_pct(pc['f1'])} | {pc['soporte']} |")
    if robustez:
        perts = list(next(iter(robustez.values())))
        mal = robustez_mal or {}
        L += ["", "## Robustez (productos conocidos de prueba: reconocidos bien / aceptados con el producto equivocado)\n",
              "| Condición | " + " | ".join(f"{n}: bien | {n}: mal" for n in robustez) + " |",
              "|---|" + "---:|---:|" * len(robustez)]
        for p in perts:
            L.append(f"| {p} | " + " | ".join(f"{_pct(robustez[n][p])} | {_pct(mal.get(n, {}).get(p))}"
                                               for n in robustez) + " |")
        L.append("\nEl resto hasta 100 % son rechazos («no reconocido»): la app pide otra foto en vez de mostrar una ficha equivocada.")
    if condiciones:
        modelos = [n for n in (app, "MobileNetV3 fine-tuning") if n in resultados]
        L += ["", "## Condiciones reales (fotos extra en data/condiciones)\n",
              "| Condición | Fotos | " + " | ".join(modelos) + " |", "|---|---:|" + "---:|" * len(modelos)]
        for c, d in condiciones.items():
            L.append(f"| {c} | {d['n']} | " + " | ".join(_pct(d.get(n)) for n in modelos) + " |")
    if lat.get("latencia_mediana_ms"):
        L += ["", "## Latencia en CPU por foto (mediana)\n", "| Variante | ms |", "|---|---:|"]
        for k, v in lat["latencia_mediana_ms"].items():
            L.append(f"| {k.replace(chr(10), ' — ')} | {v:.1f} |")
        if lat.get("tamano_mb"):
            L += ["", "| Archivo ONNX | MB |", "|---|---:|"]
            L += [f"| {k} | {v} |" for k, v in lat["tamano_mb"].items()]
    L += ["", "## Figuras\n", "- `curvas_clasificador.png`, `umbral_*.png` (validación)",
          "- `confusion_*.png`, `confianza_prueba_*.png`, `errores_*.png`, `robustez.png`, `latencia.png` (prueba)",
          "- `experimentos/` (curva de aprendizaje, ablación de k, comparación de backbones, t-SNE)"]
    (res / "resumen.md").write_text("\n".join(L) + "\n", encoding="utf-8")
