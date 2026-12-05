"""`python run.py experimentos`: experimentos que justifican las decisiones de diseño.

1. Comparación de extractores congelados (mismo kNN, mismo umbral calibrado): DINOv2 autosupervisado
   frente a redes supervisadas en ImageNet, y kNN frente a un clasificador lineal sobre DINOv2.
2. Ablación del método de puntaje: k del kNN (1, 3, 5, 10) y prototipo por clase.
3. Curva de aprendizaje: cuántas fotos por producto hacen falta (repetida con 10 sorteos).
4. Mapa t-SNE de los embeddings de prueba (productos + objetos ajenos).

Todo se mide en PRUEBA (sesión nunca vista) y con el umbral elegido en VALIDACIÓN, igual que el sistema final.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score

from .config import DESCONOCIDO, cargar_fichas, dir_resultados, dispositivo, guardar_json
from .datos import cargar_imagen, clases_de, filtrar, leer_splits, origen_desconocido, preprocesar
from .graficos import AZUL, GRIS, NARANJA, ROJO, VERDE, _guardar, plt
from .modelos import Extractor, crear_backbone, inferir_en_lotes, media_std
from .umbral import calibrar_umbral

# (nombre para el informe, nombre timm, tipo de preentrenamiento)
EXTRACTORES = [
    ("DINOv2 ViT-S/14", "vit_small_patch14_dinov2.lvd142m", "autosupervisado (LVD-142M)"),
    ("ViT-S/16 supervisado", "vit_small_patch16_224.augreg_in21k_ft_in1k", "supervisado (ImageNet-21k → 1k)"),
    ("MobileNetV3-L", "mobilenetv3_large_100", "supervisado (ImageNet-1k)"),
    ("ResNet-50", "resnet50.a1_in1k", "supervisado (ImageNet-1k)"),
]
TAMANOS_CURVA = [1, 2, 3, 5, 10, 20, 40]
REPETICIONES = 10


def _etiquetas(fotos, clases):
    return np.array([clases.index(f.clase) if f.clase != DESCONOCIDO else -1 for f in fotos])


def puntajes_knn(emb, galeria, etiq, n_clases, k=3):
    sims = emb @ galeria.T
    out = np.zeros((len(emb), n_clases), dtype=np.float32)
    for i in range(n_clases):
        s = sims[:, etiq == i]
        kk = min(k, s.shape[1])
        out[:, i] = -np.sort(-s, axis=1)[:, :kk].mean(axis=1)
    return out


def puntajes_prototipo(emb, galeria, etiq, n_clases):
    protos = np.stack([galeria[etiq == i].mean(0) for i in range(n_clases)])
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    return emb @ protos.T


def medir(P_val, y_val, P_test, y_test) -> dict:
    """Calibra el umbral en validación y mide en prueba."""
    tau, info = calibrar_umbral(P_val, y_val)
    pred, conf = P_test.argmax(1), P_test.max(1)
    con = y_test >= 0
    acepta = conf >= tau
    return {
        "umbral": tau,
        "exactitud_cerrada": float((pred[con] == y_test[con]).mean()),
        "exactitud_sistema": float((acepta & (pred == y_test))[con].mean()),
        "rechazo_desconocidos": float((~acepta[~con]).mean()) if (~con).any() else None,
        "auroc": float(roc_auc_score(con.astype(int), conf)) if (~con).any() else None,
        "J_prueba": float(((acepta & (pred == y_test))[con].mean() + (~acepta[~con]).mean()) / 2)
        if (~con).any() else None,
    }


def _embeber(nombre_timm, fotos, imgs, tam, recorte, dev):
    backbone = crear_backbone(nombre_timm, tam)
    media, std = media_std(backbone)
    ext = Extractor(backbone).to(dev).eval()
    x = np.stack([preprocesar(imgs[f.ruta], tam, recorte, media, std) for f in fotos])
    t0 = time.perf_counter()
    emb = inferir_en_lotes(ext, x, dev)
    seg = time.perf_counter() - t0
    n_param = sum(p.numel() for p in backbone.parameters())
    del ext, backbone
    return emb.astype(np.float32), {"parametros_M": round(n_param / 1e6, 1), "dim": int(emb.shape[1]),
                                    "ms_por_foto": round(1000 * seg / len(fotos), 2)}


def experimentos(cfg):
    fotos = leer_splits(cfg["rutas"]["splits"])
    clases = clases_de(fotos)
    C = len(clases)
    p = cfg["preprocesamiento"]
    dev = dispositivo()
    out_dir = dir_resultados(cfg) / "experimentos"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        nombres = [cargar_fichas(cfg)["productos"].get(c, {}).get("nombre", c) for c in clases]
    except FileNotFoundError:
        nombres = clases

    train, val, test = filtrar(fotos, "train", True), filtrar(fotos, "val"), filtrar(fotos, "test")
    todas = train + val + test
    imgs = {f.ruta: cargar_imagen(f.ruta) for f in todas}
    y_tr, y_va, y_te = _etiquetas(train, clases), _etiquetas(val, clases), _etiquetas(test, clases)
    n_tr, n_va = len(train), len(val)
    print(f"\nExperimentos en {dev}: {n_tr} fotos de galería, {n_va} de validación, {len(test)} de prueba")

    # ------------------------------------------------------------ 1) extractores
    embs, comparacion = {}, []
    for nombre, timm_id, pre in EXTRACTORES:
        try:
            E, info = _embeber(timm_id, todas, imgs, p["tam_imagen"], p["recorte"], dev)
        except Exception as e:  # noqa: BLE001  (sin internet para bajar pesos, etc.)
            print(f"  ✗ {nombre}: {e}")
            continue
        embs[nombre] = E
        tr, va, te = E[:n_tr], E[n_tr:n_tr + n_va], E[n_tr + n_va:]
        m = medir(puntajes_knn(va, tr, y_tr, C), y_va, puntajes_knn(te, tr, y_tr, C), y_te)
        comparacion.append({"extractor": nombre, "timm": timm_id, "preentrenamiento": pre, "metodo": "kNN (k=3)",
                            **info, **m})
        print(f"  {nombre:22s} kNN  cerrada {m['exactitud_cerrada']:.3f}  sistema {m['exactitud_sistema']:.3f}  "
              f"rechazo {m['rechazo_desconocidos']:.3f}  AUROC {m['auroc']:.3f}")

    dino = EXTRACTORES[0][0]
    if dino not in embs:
        raise RuntimeError("No se pudo calcular DINOv2; los demás experimentos lo necesitan.")
    E = embs[dino]
    tr, va, te = E[:n_tr], E[n_tr:n_tr + n_va], E[n_tr + n_va:]

    # Clasificador lineal (regresión logística) sobre DINOv2: sí se entrena, y su softmax da la confianza
    lr = LogisticRegression(C=10.0, max_iter=5000).fit(tr, y_tr)
    m = medir(lr.predict_proba(va), y_va, lr.predict_proba(te), y_te)
    comparacion.append({"extractor": dino, "timm": EXTRACTORES[0][1], "preentrenamiento": EXTRACTORES[0][2],
                        "metodo": "regresión logística (softmax)", **m})
    print(f"  {dino:22s} LogReg cerrada {m['exactitud_cerrada']:.3f}  sistema {m['exactitud_sistema']:.3f}  "
          f"rechazo {m['rechazo_desconocidos']:.3f}  AUROC {m['auroc']:.3f}")

    # ------------------------------------------------------------ 2) ablación k / prototipo
    ablacion = []
    for etiqueta, fn in [(f"kNN k={k}", (lambda a, k=k: puntajes_knn(a, tr, y_tr, C, k))) for k in (1, 3, 5, 10)] + \
                        [("prototipo (media por clase)", lambda a: puntajes_prototipo(a, tr, y_tr, C))]:
        ablacion.append({"metodo": etiqueta, **medir(fn(va), y_va, fn(te), y_te)})

    # ------------------------------------------------------------ 3) curva de aprendizaje
    rng = np.random.default_rng(cfg["datos"]["semilla"])
    curva = {}
    for nombre in [n for n in (dino, "MobileNetV3-L") if n in embs]:
        Ex = embs[nombre]
        trx, vax, tex = Ex[:n_tr], Ex[n_tr:n_tr + n_va], Ex[n_tr + n_va:]
        filas = []
        for n in TAMANOS_CURVA + ["todas"]:
            reps = []
            for _ in range(1 if n == "todas" else REPETICIONES):
                if n == "todas":
                    idx = np.arange(n_tr)
                else:
                    idx = np.concatenate([rng.choice(np.where(y_tr == c)[0], size=min(n, (y_tr == c).sum()),
                                                     replace=False) for c in range(C)])
                g, ge = trx[idx], y_tr[idx]
                reps.append(medir(puntajes_knn(vax, g, ge, C), y_va, puntajes_knn(tex, g, ge, C), y_te))
            fila = {"fotos_por_producto": n if n != "todas" else int(np.bincount(y_tr).min())}
            fila["etiqueta"] = str(n)
            for k in ("exactitud_cerrada", "exactitud_sistema", "rechazo_desconocidos", "auroc"):
                vals = np.array([r[k] for r in reps], dtype=float)
                fila[k], fila[k + "_std"] = float(vals.mean()), float(vals.std())
            filas.append(fila)
        curva[nombre] = filas

    # ------------------------------------------------------------ 4) t-SNE (prueba)
    coords = TSNE(n_components=2, perplexity=30, init="pca", random_state=cfg["datos"]["semilla"]).fit_transform(te)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    paleta = [AZUL, NARANJA, VERDE, ROJO, "#7c3aed", "#0891b2", "#be185d", "#4d7c0f"]
    for i, nom in enumerate(nombres):
        sel = y_te == i
        ax.scatter(coords[sel, 0], coords[sel, 1], s=16, color=paleta[i % len(paleta)], label=nom, alpha=0.85)
    origen = np.array([origen_desconocido(f) if f.clase == DESCONOCIDO else "" for f in test])
    for g, marcador in (("externo difícil", "x"), ("externo cotidiano", "+"), ("propio", "^")):
        sel = origen == g
        if sel.any():
            ax.scatter(coords[sel, 0], coords[sel, 1], s=18, color=GRIS, marker=marcador,
                       label=f"objeto ajeno ({g})", alpha=0.7)
    ax.set(title="t-SNE de los embeddings DINOv2 (prueba: sesión nunca vista)", xticks=[], yticks=[])
    ax.grid(False)
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _guardar(fig, out_dir / "tsne_dinov2.png")

    resultado = {"comparacion_extractores": comparacion, "ablacion_puntaje": ablacion, "curva_aprendizaje": curva,
                 "repeticiones_curva": REPETICIONES}
    guardar_json(resultado, out_dir / "experimentos.json")
    figuras(resultado, out_dir)
    _md(resultado, out_dir)
    print(f"\n✓ Experimentos en {out_dir}/ (experimentos.json, experimentos.md y figuras)")
    return resultado


def figuras(r: dict, out_dir):
    """Curva de aprendizaje y comparación de extractores (a partir de experimentos.json)."""
    curva = r["curva_aprendizaje"]
    colores = [AZUL, NARANJA, VERDE, ROJO]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    paneles = (("exactitud_cerrada", "Exactitud sin umbral"), ("exactitud_sistema", "Exactitud del sistema (con umbral)"),
               ("rechazo_desconocidos", "Rechazo de objetos ajenos"))
    for j, (nombre, filas) in enumerate(curva.items()):
        xs = [f["fotos_por_producto"] for f in filas[:-1]]
        for a, (k, tit) in zip(ax, paneles):
            mu = np.array([f[k] for f in filas[:-1]])
            sd = np.array([f[k + "_std"] for f in filas[:-1]])
            a.plot(xs, mu, "o-", ms=4, color=colores[j], label=f"{nombre} + kNN")
            a.fill_between(xs, mu - sd, mu + sd, color=colores[j], alpha=0.15)
            a.set(title=tit, xlabel="fotos de galería por producto", xscale="log", ylim=(0.7, 1.01))
            a.set_xticks(xs, [str(x) for x in xs])
            a.minorticks_off()
    ax[0].set_ylabel("tasa en prueba")
    ax[0].legend(frameon=False, loc="lower right", fontsize=8)
    _guardar(fig, out_dir / "curva_aprendizaje.png")

    comp = r["comparacion_extractores"]
    if comp:
        orden = sorted(range(len(comp)), key=lambda i: comp[i]["J_prueba"] or 0)
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(comp) + 1.3))
        marcas = (("exactitud_sistema", VERDE, "o", "exactitud del sistema"),
                  ("rechazo_desconocidos", NARANJA, "s", "rechazo de ajenos"),
                  ("J_prueba", AZUL, "D", "J = promedio de ambas"))
        for fila, i in enumerate(orden):
            c = comp[i]
            vals = [c[k] for k, *_ in marcas]
            ax.plot([min(vals), max(vals)], [fila, fila], color=GRIS, lw=1, alpha=0.5, zorder=1)
            for (k, col, m, lab), v in zip(marcas, vals):
                ax.scatter(v, fila, color=col, marker=m, s=46, zorder=3, label=lab if fila == 0 else None)
            ax.text(1.003, fila, f"J {100 * c['J_prueba']:.1f}", va="center", fontsize=8, color=AZUL)
        ax.set_yticks(range(len(orden)), [f"{comp[i]['extractor']} · {comp[i]['metodo']}" for i in orden], fontsize=8.5)
        ax.set(xlim=(0.8, 1.03), xlabel="tasa en prueba (umbral elegido en validación)",
               title="Extractores congelados: aciertos con umbral, rechazo de ajenos y J")
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.25))
        _guardar(fig, out_dir / "comparacion_extractores.png")


def _p(x):
    return "—" if x is None else f"{100 * x:.1f} %"


def _md(r, out_dir):
    L = ["# Experimentos (prueba = sesión nunca vista; umbral elegido en validación)\n",
         "## 1. Extractores congelados y método de clasificación\n",
         "| Extractor | Preentrenamiento | Método | Parámetros | Dim. | Exactitud sin umbral | Exactitud sistema | "
         "Rechazo de ajenos | J (prueba) | AUROC |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in r["comparacion_extractores"]:
        L.append(f"| {c['extractor']} | {c['preentrenamiento']} | {c['metodo']} | "
                 f"{str(c['parametros_M']) + ' M' if 'parametros_M' in c else '—'} | {c.get('dim', '—')} | {_p(c['exactitud_cerrada'])} | "
                 f"{_p(c['exactitud_sistema'])} | {_p(c['rechazo_desconocidos'])} | {_p(c['J_prueba'])} | "
                 f"{'—' if c['auroc'] is None else format(c['auroc'], '.3f')} |")
    L += ["", "## 2. Ablación del puntaje (DINOv2)\n",
          "| Puntaje | Umbral | Exactitud sin umbral | Exactitud sistema | Rechazo de ajenos | J (prueba) | AUROC |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for a in r["ablacion_puntaje"]:
        L.append(f"| {a['metodo']} | {a['umbral']:.3f} | {_p(a['exactitud_cerrada'])} | {_p(a['exactitud_sistema'])} | "
                 f"{_p(a['rechazo_desconocidos'])} | {_p(a['J_prueba'])} | {'—' if a['auroc'] is None else format(a['auroc'], '.3f')} |")
    L += ["", f"## 3. Curva de aprendizaje (media ± desvío de {r['repeticiones_curva']} sorteos)\n"]
    for nombre, filas in r["curva_aprendizaje"].items():
        L += [f"**{nombre} + kNN**\n", "| Fotos por producto | Exactitud sin umbral | Exactitud sistema | "
              "Rechazo de ajenos | AUROC |", "|---:|---:|---:|---:|---:|"]
        for f in filas:
            L.append(f"| {f['etiqueta']} | {_p(f['exactitud_cerrada'])} ± {100 * f['exactitud_cerrada_std']:.1f} | "
                     f"{_p(f['exactitud_sistema'])} ± {100 * f['exactitud_sistema_std']:.1f} | "
                     f"{_p(f['rechazo_desconocidos'])} | {f['auroc']:.3f} |")
        L.append("")
    L += ["Figuras: `comparacion_extractores.png`, `curva_aprendizaje.png`, `tsne_dinov2.png`."]
    (out_dir / "experimentos.md").write_text("\n".join(L) + "\n", encoding="utf-8")
