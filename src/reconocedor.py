"""Inferencia: la MISMA clase la usan la app y la evaluación, así las métricas reflejan lo que ve el usuario.

Backends:
  - onnx:    ONNX Runtime en CPU (despliegue; no necesita PyTorch).
  - torch:   PyTorch (entrenamiento / comparación).
  - ninguno: sin red; solo convierte salidas ya calculadas en puntajes (para calibrar).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import leer_json
from .datos import preprocesar


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Reconocedor:
    def __init__(self, carpeta: Path | str, backend: str = "onnx", variante: str | None = None,
                 metodo: str | None = None, modelo_torch=None, dispositivo=None):
        self.carpeta = Path(carpeta)
        self.meta = leer_json(self.carpeta / "meta.json")
        self.tipo = self.meta["tipo"]
        self.clases: list[str] = self.meta["clases"]
        self.tam, self.recorte = self.meta["tam"], self.meta["recorte"]
        self.media, self.std = self.meta["media"], self.meta["std"]

        if self.tipo == "embeddings":
            self.metodo = metodo or self.meta.get("metodo", "knn")
            self.k = int(self.meta.get("k", 3))
            g = np.load(self.carpeta / "galeria.npz")
            self.galeria = g["embeddings"].astype(np.float32)
            self.etiq_galeria = g["etiquetas"].astype(int)
            protos = np.stack([self.galeria[self.etiq_galeria == i].mean(0) for i in range(len(self.clases))])
            self.prototipos = protos / np.linalg.norm(protos, axis=1, keepdims=True)
            clave_umbral = self.metodo
        else:
            self.metodo = "softmax"
            clave_umbral = "softmax"
        self.umbral = float(self.meta.get("umbrales", {}).get(clave_umbral, 0.0))

        self.backend = backend
        self.variante = None
        if backend == "onnx":
            self.variante = variante or self.meta.get("onnx_preferido", "fp32")
            ruta = self.carpeta / f"modelo_{self.variante}.onnx"
            if not ruta.exists():
                ruta, self.variante = self.carpeta / "modelo_fp32.onnx", "fp32"
            if ruta.exists():
                import onnxruntime as ort

                self.sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
                self.nombre_entrada = self.sesion.get_inputs()[0].name
            else:  # todavía no se exportó: se usa PyTorch
                self.backend = "torch"
        if self.backend == "torch":
            self._preparar_torch(modelo_torch, dispositivo)

    # ------------------------------------------------------------------ redes
    def _preparar_torch(self, modelo_torch, dispositivo):
        import torch

        from .config import dispositivo as disp_auto
        from .modelos import Extractor, crear_backbone

        self.dispositivo = dispositivo or disp_auto()
        if modelo_torch is None:
            if self.tipo == "embeddings":
                modelo_torch = Extractor(crear_backbone(self.meta["backbone"], self.tam))
            else:
                modelo_torch = crear_backbone(self.meta["backbone"], self.tam, len(self.clases), pretrained=False)
                estado = torch.load(self.carpeta / "modelo.pt", map_location="cpu", weights_only=True)
                modelo_torch.load_state_dict(estado)
        self.modelo = modelo_torch.to(self.dispositivo).eval()

    def _red(self, x: np.ndarray) -> np.ndarray:
        """x: (B, 3, H, W) preprocesado -> embeddings normalizados o logits."""
        if self.backend == "onnx":
            return self.sesion.run(None, {self.nombre_entrada: x.astype(np.float32)})[0]
        if self.backend == "torch":
            from .modelos import inferir_en_lotes

            return inferir_en_lotes(self.modelo, x, self.dispositivo)
        raise RuntimeError("Reconocedor creado sin red (backend='ninguno').")

    # --------------------------------------------------------------- puntajes
    def puntajes_desde_salida(self, salida: np.ndarray, metodo: str | None = None) -> np.ndarray:
        """Convierte la salida de la red en un puntaje por producto (B, C)."""
        if self.tipo == "clasificador":
            return _softmax(salida)
        metodo = metodo or self.metodo
        if metodo == "prototipo":
            return salida @ self.prototipos.T
        sims = salida @ self.galeria.T  # similitud coseno con cada foto de la galería
        puntajes = np.zeros((len(salida), len(self.clases)), dtype=np.float32)
        for i in range(len(self.clases)):
            s = sims[:, self.etiq_galeria == i]
            k = min(self.k, s.shape[1])
            puntajes[:, i] = -np.sort(-s, axis=1)[:, :k].mean(axis=1)  # media de los k más parecidos
        return puntajes

    def preprocesar(self, img) -> np.ndarray:
        return preprocesar(img, self.tam, self.recorte, self.media, self.std)

    def puntajes_imagenes(self, imgs, lote: int = 32) -> np.ndarray:
        salidas = []
        for i in range(0, len(imgs), lote):
            x = np.stack([self.preprocesar(im) for im in imgs[i:i + lote]])
            salidas.append(self._red(x))
        return self.puntajes_desde_salida(np.concatenate(salidas))

    # ------------------------------------------------------------- predicción
    def predecir(self, img) -> dict:
        """Una foto (PIL RGB) -> resultado listo para la app."""
        t0 = time.perf_counter()
        p = self.puntajes_desde_salida(self._red(self.preprocesar(img)[None]))[0]
        ms = (time.perf_counter() - t0) * 1000
        orden = np.argsort(-p)
        mejor = int(orden[0])
        return {
            "clase": self.clases[mejor],
            "confianza": float(p[mejor]),
            "umbral": self.umbral,
            "reconocido": bool(p[mejor] >= self.umbral),
            "ranking": [{"clase": self.clases[int(i)], "puntaje": float(p[i])} for i in orden],
            "latencia_modelo_ms": round(ms, 1),
        }

    def descripcion(self) -> str:
        if self.tipo == "embeddings":
            return f"{self.meta['backbone']} + similitud coseno ({self.metodo})"
        return f"{self.meta['backbone']} (fine-tuning, softmax)"
