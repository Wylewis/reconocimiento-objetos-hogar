"""Genera los diagramas del informe: arquitectura de la app y pipeline de entrenamiento.

    python scripts/diagramas.py   ->  docs/figuras/arquitectura.png y docs/figuras/pipeline.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "docs" / "figuras"

TINTA, SUAVE = "#0f172a", "#475569"
COL = {"cliente": ("#dbeafe", "#2563eb"), "servidor": ("#dcfce7", "#16a34a"),
       "modelo": ("#ffedd5", "#ea580c"), "datos": ("#f3e8ff", "#7c3aed"), "gris": ("#f1f5f9", "#64748b")}


def caja(ax, x, y, w, h, titulo, texto="", estilo="cliente", fs=10):
    fondo, borde = COL[estilo]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fondo, ec=borde, lw=1.6))
    if texto:
        ax.text(x + w / 2, y + h - 0.22, titulo, ha="center", va="top", fontsize=fs, weight="bold", color=TINTA)
        ax.text(x + w / 2, y + h - 0.55, texto, ha="center", va="top", fontsize=fs - 2, color=SUAVE, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, titulo, ha="center", va="center", fontsize=fs, weight="bold", color=TINTA)


def flecha(ax, a, b, texto="", color=SUAVE, curva=0.0, desplaz=(0, 0.12), fs=8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.4, color=color,
                                 connectionstyle=f"arc3,rad={curva}"))
    if texto:
        ax.text((a[0] + b[0]) / 2 + desplaz[0], (a[1] + b[1]) / 2 + desplaz[1], texto, ha="center", va="bottom",
                fontsize=fs, color=color)


def arquitectura():
    fig, ax = plt.subplots(figsize=(12.3, 5.6))
    ax.set(xlim=(0, 12.3), ylim=(0, 5.6))
    ax.axis("off")
    d = 0.55  # desplazamiento del servidor para dejar lugar a las etiquetas de las flechas

    caja(ax, 0.1, 1.4, 2.5, 2.9, "Cliente (celular)",
         "Navegador web\n─────────────\nCámara en vivo\n(getUserMedia) +\nrecuadro guía\n\nSubir imagen\n(alternativa)\n\nFicha · confianza ·\n«Escanear otro»\n· lectura en voz alta", "cliente")
    ax.add_patch(FancyBboxPatch((3.5 + d - 0.2, 0.35), 8.25, 4.9, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#f8fafc", ec="#94a3b8", lw=1.2, ls="--"))
    ax.text(3.5 + d, 5.0, "Servidor local (computadora del equipo) · FastAPI + ONNX Runtime (CPU, sin PyTorch)",
            fontsize=9, color=SUAVE, va="center")
    caja(ax, 3.8 + d - 0.2, 2.75, 2.2, 1.6, "API REST", "POST /api/reconocer\nGET /api/info", "servidor")
    caja(ax, 6.4 + d - 0.2, 2.75, 2.3, 1.6, "Preprocesamiento", "EXIF · 512 px\nrecorte central 224\nnormalización", "servidor")
    caja(ax, 9.1 + d - 0.2, 2.75, 2.4, 1.6, "Modelo ONNX", "DINOv2 ViT-S/14\n(ONNX FP32, 88 MB)\n→ embedding 384-d", "modelo")
    caja(ax, 9.1 + d - 0.2, 0.65, 2.4, 1.6, "Galería", "embeddings de las\nfotos de entrenamiento\n(galeria.npz)", "datos")
    caja(ax, 6.4 + d - 0.2, 0.65, 2.3, 1.6, "Decisión", "kNN coseno (k = 3)\nconfianza ≥ umbral τ\n→ producto / rechazo", "modelo")
    caja(ax, 3.8 + d - 0.2, 0.65, 2.2, 1.6, "Base de fichas", "fichas/productos.json\n(≥ 3 campos por\nproducto)", "datos")
    x0 = d - 0.2
    flecha(ax, (2.6, 3.75), (3.8 + x0, 3.75), "foto JPEG\n(≤ 1024 px)", color=COL["cliente"][1], fs=7.5)
    flecha(ax, (3.8 + x0, 3.05), (2.6, 3.05), "JSON: producto,\nficha, confianza,\ntop-3, latencia",
           color=COL["servidor"][1], desplaz=(0, -0.72), fs=7.5)
    flecha(ax, (6.0 + x0, 3.55), (6.4 + x0, 3.55))
    flecha(ax, (8.7 + x0, 3.55), (9.1 + x0, 3.55))
    flecha(ax, (10.3 + x0, 2.75), (8.7 + x0, 1.75), "", color=COL["modelo"][1])
    flecha(ax, (9.1 + x0, 1.45), (8.7 + x0, 1.45), color=COL["datos"][1])
    flecha(ax, (6.4 + x0, 1.45), (6.0 + x0, 1.45), color=COL["datos"][1])
    flecha(ax, (4.9 + x0, 2.25), (4.9 + x0, 2.75), color=COL["servidor"][1])
    ax.text(4.98 + x0, 2.43, "solo si se\nreconoce", fontsize=7, color=SUAVE, va="center")
    SALIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SALIDA / "arquitectura.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(12, 2.2))
    ax.set(xlim=(0, 12), ylim=(0, 2.2))
    ax.axis("off")
    pasos = [
        ("Fotos propias", "5 productos × 3 sesiones\n648 fotos (iPhone)\n+ 226 objetos ajenos", "datos"),
        ("verificar", "división por sesión\n(train / val / test)\nMD5 contra fugas", "gris"),
        ("entrenar", "galería DINOv2\nMobileNetV3 fine-tuning\numbral τ en validación", "modelo"),
        ("exportar", "ONNX opset 18\ncuantización INT8\nlatencia en CPU", "servidor"),
        ("evaluar", "prueba = sesión 3\nmétricas, robustez,\nerrores, experimentos", "cliente"),
    ]
    w, gap = 2.05, 0.38
    for i, (t, d, e) in enumerate(pasos):
        x = 0.15 + i * (w + gap)
        caja(ax, x, 0.35, w, 1.6, t, d, e)
        if i:
            flecha(ax, (x - gap, 1.15), (x, 1.15))
    ax.text(6, 0.08, "Un solo comando reproduce todo:  python run.py todo", ha="center", fontsize=9, color=SUAVE,
            family="monospace")
    fig.savefig(SALIDA / "pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    arquitectura()
    pipeline()
    print(f"Diagramas en {SALIDA}")
