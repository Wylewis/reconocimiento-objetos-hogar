# Experimentos (prueba = sesión nunca vista; umbral elegido en validación)

## 1. Extractores congelados y método de clasificación

| Extractor | Preentrenamiento | Método | Parámetros | Dim. | Exactitud sin umbral | Exactitud sistema | Rechazo de ajenos | J (prueba) | AUROC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| DINOv2 ViT-S/14 | autosupervisado (LVD-142M) | kNN (k=3) | 21.6 M | 384 | 100.0 % | 98.8 % | 94.4 % | 96.6 % | 0.985 |
| ViT-S/16 supervisado | supervisado (ImageNet-21k → 1k) | kNN (k=3) | 21.7 M | 384 | 100.0 % | 100.0 % | 86.1 % | 93.1 % | 0.983 |
| MobileNetV3-L | supervisado (ImageNet-1k) | kNN (k=3) | 4.2 M | 1280 | 100.0 % | 100.0 % | 88.9 % | 94.4 % | 0.991 |
| ResNet-50 | supervisado (ImageNet-1k) | kNN (k=3) | 23.5 M | 2048 | 100.0 % | 100.0 % | 83.3 % | 91.7 % | 0.972 |
| DINOv2 ViT-S/14 | autosupervisado (LVD-142M) | regresión logística (softmax) | — | — | 100.0 % | 100.0 % | 88.0 % | 94.0 % | 0.977 |

## 2. Ablación del puntaje (DINOv2)

| Puntaje | Umbral | Exactitud sin umbral | Exactitud sistema | Rechazo de ajenos | J (prueba) | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| kNN k=1 | 0.611 | 100.0 % | 100.0 % | 93.5 % | 96.8 % | 0.988 |
| kNN k=3 | 0.625 | 100.0 % | 98.8 % | 94.4 % | 96.6 % | 0.985 |
| kNN k=5 | 0.628 | 100.0 % | 98.8 % | 94.4 % | 96.6 % | 0.983 |
| kNN k=10 | 0.602 | 100.0 % | 98.2 % | 94.4 % | 96.3 % | 0.981 |
| prototipo (media por clase) | 0.585 | 100.0 % | 95.3 % | 93.5 % | 94.4 % | 0.984 |

## 3. Curva de aprendizaje (media ± desvío de 10 sorteos)

**DINOv2 ViT-S/14 + kNN**

| Fotos por producto | Exactitud sin umbral | Exactitud sistema | Rechazo de ajenos | AUROC |
|---:|---:|---:|---:|---:|
| 1 | 99.3 % ± 2.1 | 96.2 % ± 7.1 | 85.6 % | 0.957 |
| 2 | 100.0 % ± 0.0 | 95.5 % ± 5.4 | 90.5 % | 0.968 |
| 3 | 100.0 % ± 0.0 | 98.6 % ± 2.2 | 89.2 % | 0.971 |
| 5 | 100.0 % ± 0.0 | 99.1 % ± 1.3 | 87.6 % | 0.972 |
| 10 | 100.0 % ± 0.0 | 98.9 % ± 1.5 | 89.5 % | 0.977 |
| 20 | 100.0 % ± 0.0 | 97.2 % ± 2.5 | 93.5 % | 0.981 |
| 40 | 100.0 % ± 0.0 | 98.9 % ± 0.6 | 94.3 % | 0.985 |
| todas | 100.0 % ± 0.0 | 98.8 % ± 0.0 | 94.4 % | 0.985 |

**MobileNetV3-L + kNN**

| Fotos por producto | Exactitud sin umbral | Exactitud sistema | Rechazo de ajenos | AUROC |
|---:|---:|---:|---:|---:|
| 1 | 96.8 % ± 3.2 | 88.5 % ± 8.4 | 89.4 % | 0.955 |
| 2 | 97.6 % ± 2.5 | 92.2 % ± 7.7 | 91.9 % | 0.975 |
| 3 | 98.5 % ± 2.9 | 97.4 % ± 3.0 | 91.7 % | 0.983 |
| 5 | 99.9 % ± 0.2 | 98.4 % ± 1.8 | 88.9 % | 0.980 |
| 10 | 100.0 % ± 0.0 | 99.9 % ± 0.2 | 88.4 % | 0.987 |
| 20 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 88.4 % | 0.988 |
| 40 | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 88.8 % | 0.990 |
| todas | 100.0 % ± 0.0 | 100.0 % ± 0.0 | 88.9 % | 0.991 |

Figuras: `comparacion_extractores.png`, `curva_aprendizaje.png`, `tsne_dinov2.png`.
