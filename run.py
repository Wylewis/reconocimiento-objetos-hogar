#!/usr/bin/env python
"""Punto de entrada del proyecto.

    python run.py verificar      # revisa fotos y fichas, divide por sesiones, tabla de conteo
    python run.py entrenar       # galería DINOv2 + MobileNetV3 + calibración de umbrales
    python run.py exportar       # ONNX FP32/INT8 + latencia
    python run.py evaluar        # métricas en prueba, robustez, errores, resumen.md
    python run.py experimentos   # comparación de extractores, ablación de k, curva de aprendizaje, t-SNE
    python run.py todo           # los cinco pasos anteriores en orden
    python run.py app            # levanta la aplicación web (http://localhost:8000)
    python run.py app --https    # igual, con certificado autofirmado (cámara en vivo desde el celular)
    python run.py presentar      # modo presentación: autotest + HTTPS + QR para el celular (ver presentar.command)

Opción global: --config otra_config.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def main() -> int:
    ap = argparse.ArgumentParser(description="Reconocimiento visual de productos")
    ap.add_argument("comando", choices=["verificar", "entrenar", "exportar", "evaluar", "experimentos", "todo", "app",
                                         "presentar"])
    ap.add_argument("--config", default=None, help="ruta a config.yaml")
    ap.add_argument("--solo", choices=["embeddings", "clasificador"], help="(entrenar) un solo modelo")
    ap.add_argument("--https", action="store_true", help="(app) servir con HTTPS autofirmado")
    ap.add_argument("--sin-navegador", action="store_true", help="(presentar) no abrir el navegador de la compu")
    args = ap.parse_args()

    from src.config import cargar_config

    cfg = cargar_config(args.config)
    if args.config:
        os.environ["PROYECTO_CONFIG"] = str(cfg["_ruta_config"])

    if args.comando in ("verificar", "todo"):
        from src.verificar import verificar

        if not verificar(cfg):
            return 1
    if args.comando in ("entrenar", "todo"):
        from src.entrenar import entrenar

        entrenar(cfg, args.solo)
    if args.comando in ("exportar", "todo"):
        from src.exportar import exportar

        exportar(cfg)
    if args.comando in ("evaluar", "todo"):
        from src.evaluar import evaluar

        evaluar(cfg)
    if args.comando in ("experimentos", "todo"):
        from src.experimentos import experimentos

        experimentos(cfg)
    if args.comando == "app":
        from app.servidor import ejecutar

        ejecutar(cfg, https=args.https)
    if args.comando == "presentar":
        from app.presentar import presentar

        presentar(cfg, abrir_navegador=not args.sin_navegador)
    return 0


if __name__ == "__main__":
    sys.exit(main())
