# Resumen de resultados (generado automáticamente)

## Dataset

| Producto | Entrenamiento | Validación | Prueba | Total | Sesiones |
|---|---:|---:|---:|---:|---|
| Airpods | 66 | 30 | 27 | 123 | sesion1, sesion2, sesion3 |
| Cereal | 56 | 49 | 47 | 152 | sesion1, sesion2, sesion3 |
| Llave | 57 | 33 | 30 | 120 | sesion1, sesion2, sesion3 |
| Taza | 47 | 41 | 40 | 128 | sesion1, sesion2, sesion3 |
| Zapatilla | 69 | 30 | 26 | 125 | sesion1, sesion2, sesion3 |
| (desconocidos externos, Caltech-256) | 0 | 118 | 108 | 226 | 25 categorías |


## Comparación de modelos (conjunto de prueba)

| Modelo | Exactitud (sin umbral) | F1 macro (sin umbral) | Exactitud sistema (conocidos) | F1 macro sistema | Rechazo de desconocidos | AUROC | Falso rechazo | Umbral | Latencia CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DINOv2 + kNN **(app)** | 100.0 % | 100.0 % | 98.8 % | 97.1 % | 94.4 % | 0.985 | 1.2 % | 0.625 | 13 ms |
| DINOv2 + prototipo | 100.0 % | 100.0 % | 95.3 % | 94.9 % | 93.5 % | 0.984 | 4.7 % | 0.585 | 13 ms |
| MobileNetV3 fine-tuning | 92.9 % | 92.8 % | 84.1 % | 84.0 % | 84.3 % | 0.927 | 15.3 % | 0.985 | 4 ms |

## Rechazo de objetos desconocidos según su origen (prueba)

| Modelo | externo cotidiano (n=69) | externo difícil (n=39) |
|---|---:|---:|
| DINOv2 + kNN | 100.0 % | 84.6 % |
| DINOv2 + prototipo | 100.0 % | 82.1 % |
| MobileNetV3 fine-tuning | 84.1 % | 84.6 % |

## Fondo sin producto (esquinas de las fotos de prueba; se espera «no reconocido»)

| Modelo | Recortes | Rechazados |
|---|---:|---:|
| DINOv2 + kNN | 680 | 99.6 % |
| MobileNetV3 fine-tuning | 680 | 96.2 % |

## Objetos ajenos aceptados por error — DINOv2 + kNN (6)

| Archivo | Categoría | Confundido con | Confianza |
|---|---|---|---:|
| auriculares_05.jpg | dificil_auriculares | Auriculares Apple AirPods Max | 0.687 |
| auriculares_09.jpg | dificil_auriculares | Auriculares Apple AirPods Max | 0.764 |
| caja_cereal_06.jpg | dificil_caja_cereal | Cereal Kellogg's Zucaritas (Family Pack) | 0.716 |
| zapatilla_06.jpg | dificil_zapatilla | Zapatilla On Cloud negra | 0.747 |
| zapatilla_08.jpg | dificil_zapatilla | Zapatilla On Cloud negra | 0.703 |
| zapatilla_tenis_04.jpg | dificil_zapatilla_tenis | Zapatilla On Cloud negra | 0.664 |

## Métricas por producto — DINOv2 + kNN (con umbral)

| Producto | Precisión | Recall | F1 | Fotos |
|---|---:|---:|---:|---:|
| Auriculares Apple AirPods Max | 92.6 % | 92.6 % | 92.6 % | 27 |
| Cereal Kellogg's Zucaritas (Family Pack) | 97.9 % | 100.0 % | 98.9 % | 47 |
| Llave del auto con control remoto | 100.0 % | 100.0 % | 100.0 % | 30 |
| Taza de cerámica con asa color caramelo | 100.0 % | 100.0 % | 100.0 % | 40 |
| Zapatilla On Cloud negra | 89.7 % | 100.0 % | 94.5 % | 26 |

## Robustez (productos conocidos de prueba: reconocidos bien / aceptados con el producto equivocado)

| Condición | DINOv2 + kNN: bien | DINOv2 + kNN: mal | MobileNetV3 fine-tuning: bien | MobileNetV3 fine-tuning: mal |
|---|---:|---:|---:|---:|
| original | 98.8 % | 0.0 % | 84.1 % | 0.6 % |
| poca luz | 96.5 % | 0.0 % | 78.8 % | 0.0 % |
| sobreexposición | 99.4 % | 0.0 % | 74.1 % | 0.6 % |
| desenfoque | 87.1 % | 0.0 % | 70.0 % | 0.0 % |
| oclusión 25 % | 18.8 % | 0.0 % | 46.5 % | 2.4 % |
| rotación 30° | 94.7 % | 0.0 % | 84.7 % | 0.0 % |
| ruido | 83.5 % | 0.0 % | 25.9 % | 0.0 % |
| baja resolución | 58.8 % | 0.0 % | 61.2 % | 0.0 % |

El resto hasta 100 % son rechazos («no reconocido»): la app pide otra foto en vez de mostrar una ficha equivocada.

## Latencia en CPU por foto (mediana)

| Variante | ms |
|---|---:|
| DINOv2 — PyTorch CPU | 16.2 |
| DINOv2 — ONNX FP32 | 13.0 |
| DINOv2 — ONNX INT8 | 13.4 |
| MobileNetV3 — PyTorch CPU | 64.9 |
| MobileNetV3 — ONNX FP32 | 3.6 |
| MobileNetV3 — ONNX INT8 | 10.5 |

| Archivo ONNX | MB |
|---|---:|
| DINOv2 FP32 | 87.7 |
| DINOv2 INT8 | 22.5 |
| MobileNetV3 FP32 | 17.1 |
| MobileNetV3 INT8 | 4.4 |

## Figuras

- `curvas_clasificador.png`, `umbral_*.png` (validación)
- `confusion_*.png`, `confianza_prueba_*.png`, `errores_*.png`, `robustez.png`, `latencia.png` (prueba)
- `experimentos/` (curva de aprendizaje, ablación de k, comparación de backbones, t-SNE)
