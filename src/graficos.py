"""Figuras para el informe (se guardan en results/)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AZUL, NARANJA, GRIS, VERDE, ROJO = "#2563eb", "#ea580c", "#6b7280", "#16a34a", "#dc2626"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def _guardar(fig, ruta: Path):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


def curvas_entrenamiento(hist: list[dict], epocas_congelado: int, ruta: Path):
    ep = [h["epoca"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [h["train_loss"] for h in hist], color=AZUL, label="entrenamiento")
    ax[0].plot(ep, [h["val_loss"] for h in hist], color=NARANJA, label="validación")
    ax[0].set(title="Pérdida (entropía cruzada)", xlabel="época")
    ax[1].plot(ep, [h["train_acc"] for h in hist], color=AZUL, label="entrenamiento")
    ax[1].plot(ep, [h["val_acc"] for h in hist], color=NARANJA, label="validación")
    ax[1].set(title="Exactitud", xlabel="época", ylim=(0, 1.02))
    for a in ax:
        a.axvline(epocas_congelado + 0.5, color=GRIS, ls="--", lw=1)
        a.legend(frameon=False)
    ax[0].text(epocas_congelado + 0.6, ax[0].get_ylim()[1] * 0.92, "descongelado", color=GRIS, fontsize=8)
    _guardar(fig, ruta)


def matriz_confusion(cm: np.ndarray, filas: list[str], cols: list[str], titulo: str, ruta: Path):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 2.5, 0.9 * len(filas) + 1.8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(filas)), filas)
    ax.set(xlabel="Predicción", ylabel="Real", title=titulo)
    _guardar(fig, ruta)


def distribucion_confianza(conf_ok, conf_err, conf_desc, tau: float, curva, titulo: str, ruta: Path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    bins = np.linspace(min(np.min(c) for c in (conf_ok, conf_err, conf_desc) if len(c)),
                       max(np.max(c) for c in (conf_ok, conf_err, conf_desc) if len(c)), 30)
    if len(conf_ok):
        ax[0].hist(conf_ok, bins=bins, alpha=0.7, color=VERDE, label="conocido, bien clasificado")
    if len(conf_err):
        ax[0].hist(conf_err, bins=bins, alpha=0.7, color=NARANJA, label="conocido, mal clasificado")
    if len(conf_desc):
        ax[0].hist(conf_desc, bins=bins, alpha=0.7, color=ROJO, label="desconocido")
    ax[0].axvline(tau, color="black", ls="--", lw=1.2, label=f"umbral = {tau:.3f}")
    ax[0].set(title="Distribución de la confianza", xlabel="confianza", ylabel="fotos")
    ax[0].legend(frameon=False, fontsize=8)
    t = [c[0] for c in curva]
    ax[1].plot(t, [c[1] for c in curva], color=VERDE, label="conocidos aceptados y correctos")
    if curva and curva[0][2] == curva[0][2]:  # no es NaN
        ax[1].plot(t, [c[2] for c in curva], color=ROJO, label="desconocidos rechazados")
    ax[1].axvline(tau, color="black", ls="--", lw=1.2)
    ax[1].set(title="Barrido del umbral", xlabel="umbral", ylabel="tasa", ylim=(-0.02, 1.02))
    ax[1].legend(frameon=False, fontsize=8)
    fig.suptitle(titulo, fontsize=10)
    _guardar(fig, ruta)


def grilla_errores(items: list[tuple], ruta: Path, columnas: int = 4):
    """items: [(imagen PIL, texto)]"""
    if not items:
        return
    filas = int(np.ceil(len(items) / columnas))
    fig, axs = plt.subplots(filas, columnas, figsize=(3 * columnas, 3.9 * filas))
    for ax in np.atleast_1d(axs).ravel():
        ax.axis("off")
    for ax, (img, texto) in zip(np.atleast_1d(axs).ravel(), items):
        ax.imshow(img)
        ax.set_title(texto, fontsize=7.5, pad=4)
    fig.subplots_adjust(hspace=0.45, wspace=0.08)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


def barras(valores: dict[str, float], titulo: str, ylabel: str, ruta: Path, formato="{:.1f}", ylim=None):
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(valores) + 2), 3.4))
    nombres = list(valores)
    b = ax.bar(nombres, [valores[n] for n in nombres], color=AZUL)
    for rect, n in zip(b, nombres):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), formato.format(valores[n]),
                ha="center", va="bottom", fontsize=8)
    ax.set(title=titulo, ylabel=ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _guardar(fig, ruta)


def barras_agrupadas(datos: dict[str, dict[str, float]], titulo: str, ylabel: str, ruta: Path):
    """datos: {serie: {categoría: valor}}"""
    series = list(datos)
    cats = list(next(iter(datos.values())))
    x = np.arange(len(cats))
    ancho = 0.8 / len(series)
    colores = [AZUL, NARANJA, VERDE, GRIS, ROJO]
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(cats) + 2), 3.6))
    for i, s in enumerate(series):
        ax.bar(x + i * ancho - 0.4 + ancho / 2, [datos[s][c] for c in cats], ancho, label=s,
               color=colores[i % len(colores)])
    ax.set_xticks(x, cats, rotation=20, ha="right")
    ax.set(title=titulo, ylabel=ylabel, ylim=(0, 1.05))
    ax.legend(frameon=False, fontsize=8)
    _guardar(fig, ruta)
