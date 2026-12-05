"""`python run.py exportar`: exporta los modelos a ONNX (FP32 e INT8), verifica que coincidan con
PyTorch y mide la latencia en CPU de cada variante."""
from __future__ import annotations

import time
import warnings

import numpy as np
import torch

from .config import dir_modelo, dir_resultados, guardar_json, leer_json
from .datos import cargar_imagen, filtrar, leer_splits
from .graficos import barras
from .reconocedor import Reconocedor


def _exportar_onnx(modelo, tam, ruta, opset):
    modelo = modelo.cpu().eval()
    x = torch.randn(1, 3, tam, tam)
    kwargs = dict(input_names=["imagen"], output_names=["salida"], opset_version=opset, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(modelo, (x,), str(ruta), dynamo=True, external_data=False,
                              dynamic_shapes={"x": {0: torch.export.Dim("lote", min=1, max=256)}}, **kwargs)
        except Exception as e:  # noqa: BLE001  -> exportador clásico como respaldo
            print(f"   (exportador dynamo falló: {type(e).__name__}; uso el clásico)")
            torch.onnx.export(modelo, (x,), str(ruta), dynamo=False,
                              dynamic_axes={"imagen": {0: "lote"}, "salida": {0: "lote"}}, **kwargs)


def _cuantizar(ruta_fp32, ruta_int8):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        pre = ruta_fp32.with_name("modelo_pre.onnx")
        quant_pre_process(str(ruta_fp32), str(pre), skip_symbolic_shape=True)
        origen = pre
    except Exception:  # noqa: BLE001
        origen = ruta_fp32
    quantize_dynamic(str(origen), str(ruta_int8), weight_type=QuantType.QInt8, per_channel=True)
    if origen != ruta_fp32:
        origen.unlink(missing_ok=True)


def _latencia(rec: Reconocedor, img, n=40, calentamiento=5) -> dict:
    for _ in range(calentamiento):
        rec.predecir(img)
    tiempos = []
    for _ in range(n):
        t0 = time.perf_counter()
        rec.predecir(img)
        tiempos.append((time.perf_counter() - t0) * 1000)
    return {"mediana_ms": float(np.median(tiempos)), "p95_ms": float(np.percentile(tiempos, 95))}


def exportar(cfg):
    ex = cfg["exportacion"]
    fotos = leer_splits(cfg["rutas"]["splits"])
    val = filtrar(fotos, "val")
    imgs_val = [cargar_imagen(f.ruta) for f in val]
    latencias, tamanos = {}, {}

    for tipo in ("embeddings", "clasificador"):
        carpeta = dir_modelo(cfg, tipo)
        if not (carpeta / "meta.json").exists():
            print(f"   (sin modelo {tipo}; se omite)")
            continue
        print(f"\nExportando {tipo}...")
        rec_torch = Reconocedor(carpeta, backend="torch", dispositivo=torch.device("cpu"))
        _exportar_onnx(rec_torch.modelo, rec_torch.tam, carpeta / "modelo_fp32.onnx", ex["opset"])
        rec_fp32 = Reconocedor(carpeta, backend="onnx", variante="fp32")

        p_torch = rec_torch.puntajes_imagenes(imgs_val)
        p_fp32 = rec_fp32.puntajes_imagenes(imgs_val)
        dif = float(np.abs(p_torch - p_fp32).max())
        acuerdo_fp32 = float((p_torch.argmax(1) == p_fp32.argmax(1)).mean())
        print(f"   ONNX FP32 vs PyTorch: diferencia máx. de puntaje {dif:.2e}, misma predicción {acuerdo_fp32:.1%}")

        meta = leer_json(carpeta / "meta.json")
        meta["onnx_preferido"] = "fp32"
        info = {"fp32_vs_torch_dif_max": dif, "fp32_vs_torch_acuerdo": acuerdo_fp32}
        if ex["cuantizar_int8"]:
            try:
                _cuantizar(carpeta / "modelo_fp32.onnx", carpeta / "modelo_int8.onnx")
                rec_int8 = Reconocedor(carpeta, backend="onnx", variante="int8")
                p_int8 = rec_int8.puntajes_imagenes(imgs_val)
                umbral = rec_fp32.umbral
                dec_fp32 = np.where(p_fp32.max(1) >= umbral, p_fp32.argmax(1), -1)
                dec_int8 = np.where(p_int8.max(1) >= umbral, p_int8.argmax(1), -1)
                acuerdo = float((dec_fp32 == dec_int8).mean())
                info["int8_vs_fp32_acuerdo_decision"] = acuerdo
                print(f"   ONNX INT8 vs FP32: misma decisión (con umbral) en {acuerdo:.1%} de validación")
            except Exception as e:  # noqa: BLE001
                print(f"   ⚠ No se pudo cuantizar a INT8: {e}")
                rec_int8 = None
        else:
            rec_int8 = None

        img = imgs_val[0]
        nombre = "DINOv2" if tipo == "embeddings" else "MobileNetV3"
        lat = {"PyTorch CPU": _latencia(rec_torch, img), "ONNX FP32": _latencia(rec_fp32, img)}
        if rec_int8 is not None:
            lat["ONNX INT8"] = _latencia(rec_int8, img)
            mas_rapido = lat["ONNX INT8"]["mediana_ms"] < lat["ONNX FP32"]["mediana_ms"]
            if info["int8_vs_fp32_acuerdo_decision"] >= ex["tolerancia_acuerdo_int8"] and mas_rapido:
                meta["onnx_preferido"] = "int8"
        for k, v in lat.items():
            latencias[f"{nombre}\n{k}"] = v["mediana_ms"]
            print(f"   latencia {k:12s}: mediana {v['mediana_ms']:.1f} ms, p95 {v['p95_ms']:.1f} ms")
        for var in ("fp32", "int8"):
            r = carpeta / f"modelo_{var}.onnx"
            if r.exists():
                tamanos[f"{nombre} {var.upper()}"] = round(r.stat().st_size / 1e6, 1)
        meta["exportacion"] = {**info, "latencia_cpu": lat, "tamano_mb": {k: v for k, v in tamanos.items()
                                                                          if k.startswith(nombre)}}
        print(f"   variante elegida para la app: ONNX {meta['onnx_preferido'].upper()}")
        guardar_json(meta, carpeta / "meta.json")

    res = dir_resultados(cfg)
    guardar_json({"latencia_mediana_ms": latencias, "tamano_mb": tamanos}, res / "latencia.json")
    if latencias:
        barras(latencias, "Latencia por foto en CPU (preprocesamiento + red + decisión)", "ms (mediana)",
               res / "latencia.png")
    print("\n✓ Exportación lista. Siguiente: python run.py evaluar")
