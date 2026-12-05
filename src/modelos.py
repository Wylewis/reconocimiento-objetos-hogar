"""Construcción de las redes (timm) usadas por los dos enfoques."""
from __future__ import annotations

import timm
import torch
import torch.nn.functional as F


def crear_backbone(nombre: str, tam: int, num_clases: int = 0, pretrained: bool = True) -> torch.nn.Module:
    """num_clases=0 -> red sin cabeza (devuelve el vector de características)."""
    kwargs = {}
    if any(t in nombre for t in ("vit", "dinov2", "deit", "clip")):
        kwargs["img_size"] = tam  # reinterpola los embeddings posicionales a la resolución elegida
    return timm.create_model(nombre, pretrained=pretrained, num_classes=num_clases, **kwargs)


def media_std(modelo: torch.nn.Module) -> tuple[list[float], list[float]]:
    pc = modelo.pretrained_cfg
    return [float(x) for x in pc["mean"]], [float(x) for x in pc["std"]]


class Extractor(torch.nn.Module):
    """Backbone preentrenado que devuelve embeddings L2-normalizados (norma 1).

    Con vectores de norma 1, el producto punto es directamente la similitud coseno.
    """

    def __init__(self, backbone: torch.nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone(x), dim=-1)


@torch.no_grad()
def inferir_en_lotes(modelo: torch.nn.Module, arrs, dispositivo, lote: int = 32):
    """arrs: arreglo numpy (N, 3, H, W). Devuelve numpy (N, D)."""
    import numpy as np

    modelo.eval()
    salidas = []
    for i in range(0, len(arrs), lote):
        x = torch.from_numpy(np.ascontiguousarray(arrs[i:i + lote])).to(dispositivo)
        salidas.append(modelo(x).float().cpu().numpy())
    return np.concatenate(salidas) if salidas else np.zeros((0, 0), dtype="float32")
