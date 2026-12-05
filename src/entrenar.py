"""`python run.py entrenar`: construye la galería de embeddings (DINOv2), entrena la línea base
(MobileNetV3 con transfer learning) y calibra el umbral de cada uno en validación."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms as T
from tqdm import tqdm

from .config import DESCONOCIDO, dir_modelo, dir_resultados, dispositivo, guardar_json, leer_json
from .datos import cargar_imagen, clases_de, filtrar, leer_splits, preprocesar
from .graficos import curvas_entrenamiento, distribucion_confianza
from .modelos import Extractor, crear_backbone, inferir_en_lotes, media_std
from .reconocedor import Reconocedor
from .umbral import calibrar_umbral



def _semillas(s: int):
    import random

    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _cargar(fotos, desc="Cargando fotos"):
    return {f.ruta: cargar_imagen(f.ruta) for f in tqdm(fotos, desc=desc, leave=False)}


def _etiquetas(fotos, clases):
    return np.array([clases.index(f.clase) if f.clase != DESCONOCIDO else -1 for f in fotos])


def _calibrar_y_graficar(cfg, puntajes, y, nombre, titulo):
    tau, info = calibrar_umbral(puntajes, y, cfg["umbral"]["percentil_sin_desconocidos"])
    pred, conf = puntajes.argmax(1), puntajes.max(1)
    conocidos = y >= 0
    distribucion_confianza(conf[conocidos & (pred == y)], conf[conocidos & (pred != y)], conf[~conocidos],
                           tau, info["curva"], titulo, dir_resultados(cfg) / f"umbral_{nombre}.png")
    return tau, info


# ---------------------------------------------------------------------------
# Enfoque principal: embeddings DINOv2 + similitud coseno
# ---------------------------------------------------------------------------

def entrenar_embeddings(cfg, fotos, imgs):
    e, p = cfg["embeddings"], cfg["preprocesamiento"]
    clases = clases_de(fotos)
    dev = dispositivo()
    print(f"\n[1/2] Embeddings: {e['backbone']} en {dev}")
    t0 = time.time()
    backbone = crear_backbone(e["backbone"], p["tam_imagen"])
    media, std = media_std(backbone)
    ext = Extractor(backbone).to(dev).eval()

    def embeber(fs):
        x = np.stack([preprocesar(imgs[f.ruta], p["tam_imagen"], p["recorte"], media, std) for f in fs])
        return inferir_en_lotes(ext, x, dev)

    train = filtrar(fotos, "train", True)
    emb = embeber(train)
    carpeta = dir_modelo(cfg, "embeddings")
    carpeta.mkdir(parents=True, exist_ok=True)
    np.savez(carpeta / "galeria.npz", embeddings=emb.astype(np.float32), etiquetas=_etiquetas(train, clases),
             rutas=np.array([str(f.ruta) for f in train]))
    meta = {"tipo": "embeddings", "backbone": e["backbone"], "tam": p["tam_imagen"], "recorte": p["recorte"],
            "media": media, "std": std, "clases": clases, "metodo": e["metodo"], "k": e["k"],
            "dim": int(emb.shape[1]), "fotos_galeria": len(train), "umbrales": {}, "calibracion": {}}
    guardar_json(meta, carpeta / "meta.json")

    val = filtrar(fotos, "val")
    emb_val, y_val = embeber(val), _etiquetas(val, clases)
    rec = Reconocedor(carpeta, backend="ninguno")
    for metodo in ("knn", "prototipo"):
        tau, info = _calibrar_y_graficar(cfg, rec.puntajes_desde_salida(emb_val, metodo), y_val,
                                         f"embeddings_{metodo}", f"DINOv2 + {metodo} (validación)")
        meta["umbrales"][metodo] = tau
        meta["calibracion"][metodo] = {k: v for k, v in info.items() if k != "curva"}
        print(f"   umbral {metodo}: {tau:.4f}  ({info['criterio']})")
    meta["segundos"] = round(time.time() - t0, 1)
    guardar_json(meta, carpeta / "meta.json")
    return meta


# ---------------------------------------------------------------------------
# Línea base: CNN con transfer learning (fine-tuning)
# ---------------------------------------------------------------------------

class _Dataset(torch.utils.data.Dataset):
    def __init__(self, imgs, etiquetas, transformar):
        self.imgs, self.etiquetas, self.transformar = imgs, etiquetas, transformar

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.transformar(self.imgs[i]), int(self.etiquetas[i])


def transform_entrenamiento(tam, media, std, volteo: bool):
    """Aumento de datos: simula cambios de encuadre, distancia, ángulo, luz y foco."""
    pasos = [T.RandomResizedCrop(tam, scale=(0.4, 1.0), ratio=(0.75, 1.333))]
    if volteo:
        pasos.append(T.RandomHorizontalFlip())
    pasos += [
        T.RandomApply([T.RandomRotation(20)], p=0.5),
        T.RandomPerspective(distortion_scale=0.2, p=0.3),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
        T.ToTensor(),
        T.Normalize(media, std),
    ]
    return T.Compose(pasos)


def _epoca(modelo, cargador, dev, optim=None):
    total, aciertos, perdida = 0, 0, 0.0
    with torch.set_grad_enabled(optim is not None):
        for x, y in cargador:
            x, y = x.to(dev), y.to(dev)
            logits = modelo(x)
            loss = F.cross_entropy(logits, y)
            if optim is not None:
                optim.zero_grad()
                loss.backward()
                optim.step()
            perdida += loss.item() * len(y)
            aciertos += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return perdida / max(total, 1), aciertos / max(total, 1)


def entrenar_clasificador(cfg, fotos, imgs):
    c, p = cfg["clasificador"], cfg["preprocesamiento"]
    clases = clases_de(fotos)
    dev = dispositivo()
    print(f"\n[2/2] Clasificador: {c['backbone']} en {dev}")
    t0 = time.time()
    modelo = crear_backbone(c["backbone"], p["tam_imagen"], num_clases=len(clases)).to(dev)
    media, std = media_std(modelo)
    tam, rec = p["tam_imagen"], p["recorte"]

    train, val = filtrar(fotos, "train", True), filtrar(fotos, "val", True)
    t_eval = lambda im: torch.from_numpy(preprocesar(im, tam, rec, media, std))  # noqa: E731
    ds_train = _Dataset([imgs[f.ruta] for f in train], _etiquetas(train, clases),
                        transform_entrenamiento(tam, media, std, c["volteo_horizontal"]))
    ds_val = _Dataset([imgs[f.ruta] for f in val], _etiquetas(val, clases), t_eval)
    # Con datasets chicos cada época se hace de varias pasadas aumentadas (vistas distintas de cada foto)
    repeticiones = max(1, -(-c["pasos_minimos_por_epoca"] * c["batch"] // max(len(ds_train), 1)))
    muestreador = torch.utils.data.RandomSampler(ds_train, replacement=False, num_samples=len(ds_train) * repeticiones)
    dl_train = torch.utils.data.DataLoader(ds_train, batch_size=c["batch"], sampler=muestreador)
    dl_val = torch.utils.data.DataLoader(ds_val, batch_size=64)

    cabeza = list(modelo.get_classifier().parameters())
    ids_cabeza = {id(q) for q in cabeza}
    cuerpo = [q for q in modelo.parameters() if id(q) not in ids_cabeza]

    hist, mejor, mejor_loss, sin_mejora = [], None, float("inf"), 0
    optim, sched = None, None
    for ep in range(1, c["epocas"] + 1):
        congelado = ep <= c["epocas_congelado"]
        if ep == 1:  # Fase 1: backbone congelado, solo la cabeza nueva
            for q in cuerpo:
                q.requires_grad_(False)
            optim = torch.optim.AdamW(cabeza, lr=c["lr_cabeza"], weight_decay=c["weight_decay"])
        if ep == c["epocas_congelado"] + 1:  # Fase 2: ajuste fino de toda la red con lr menor
            for q in cuerpo:
                q.requires_grad_(True)
            optim = torch.optim.AdamW([{"params": cuerpo, "lr": c["lr_backbone"]},
                                       {"params": cabeza, "lr": c["lr_cabeza"] / 3}],
                                      weight_decay=c["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=c["epocas"] - c["epocas_congelado"])
        modelo.train(not congelado)  # con el cuerpo congelado, BatchNorm queda en modo evaluación
        tl, ta = _epoca(modelo, dl_train, dev, optim)
        modelo.eval()
        vl, va = _epoca(modelo, dl_val, dev)
        if sched and not congelado:
            sched.step()
        hist.append({"epoca": ep, "fase": "cabeza" if congelado else "completo", "train_loss": tl,
                     "train_acc": ta, "val_loss": vl, "val_acc": va})
        marca = ""
        if vl < mejor_loss - 1e-4:
            mejor_loss, mejor, sin_mejora, marca = vl, (ep, copy.deepcopy(modelo.state_dict())), 0, " *"
        elif not congelado:
            sin_mejora += 1
        print(f"   época {ep:2d} [{hist[-1]['fase']:8s}] pérdida {tl:.3f}/{vl:.3f}  exactitud {ta:.3f}/{va:.3f}{marca}")
        if sin_mejora >= c["paciencia"]:
            print(f"   early stopping: {c['paciencia']} épocas sin mejorar la pérdida de validación")
            break

    modelo.load_state_dict(mejor[1])
    modelo.eval()
    carpeta = dir_modelo(cfg, "clasificador")
    carpeta.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in modelo.state_dict().items()}, carpeta / "modelo.pt")
    res = dir_resultados(cfg)
    guardar_json(hist, res / "curvas_clasificador.json")
    curvas_entrenamiento(hist, c["epocas_congelado"], res / "curvas_clasificador.png")

    val_todo = filtrar(fotos, "val")
    x = np.stack([preprocesar(imgs[f.ruta], tam, rec, media, std) for f in val_todo])
    logits = inferir_en_lotes(modelo, x, dev)
    meta = {"tipo": "clasificador", "backbone": c["backbone"], "tam": tam, "recorte": rec, "media": media,
            "std": std, "clases": clases, "umbrales": {}, "calibracion": {},
            "entrenamiento": {"hiperparametros": c, "mejor_epoca": mejor[0], "epocas_corridas": len(hist),
                              "parametros": int(sum(q.numel() for q in modelo.parameters())),
                              "fotos_train": len(train), "fotos_val": len(val),
                              "pasadas_por_epoca": repeticiones}}
    guardar_json(meta, carpeta / "meta.json")
    puntajes = Reconocedor(carpeta, backend="ninguno").puntajes_desde_salida(logits)
    tau, info = _calibrar_y_graficar(cfg, puntajes, _etiquetas(val_todo, clases), "clasificador",
                                     f"{c['backbone']} softmax (validación)")
    meta["umbrales"]["softmax"] = tau
    meta["calibracion"]["softmax"] = {k: v for k, v in info.items() if k != "curva"}
    meta["segundos"] = round(time.time() - t0, 1)
    guardar_json(meta, carpeta / "meta.json")
    print(f"   mejor época {mejor[0]}, umbral softmax: {tau:.4f}  ({info['criterio']})")
    return meta


def entrenar(cfg, solo: str | None = None):
    _semillas(cfg["datos"]["semilla"])
    fotos = leer_splits(cfg["rutas"]["splits"])
    necesarias = [f for f in fotos if f.split in ("train", "val")]
    imgs = _cargar(necesarias)
    resumen = {}
    if solo in (None, "embeddings"):
        resumen["embeddings"] = entrenar_embeddings(cfg, fotos, imgs)
    if solo in (None, "clasificador"):
        resumen["clasificador"] = entrenar_clasificador(cfg, fotos, imgs)
    print("\n✓ Entrenamiento listo. Siguiente: python run.py exportar  (y luego evaluar)")
    return resumen
