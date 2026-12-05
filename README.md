# «¿Qué es esto?» — Reconocimiento visual de objetos personales del hogar

Aplicación web que, a partir de una foto tomada con la cámara del celular, **reconoce uno de cinco objetos personales de la casa y muestra su ficha**: descripción, características, dónde se guarda y cómo cuidarlo. Puede leer la ficha en voz alta. Si la confianza no alcanza un umbral calibrado con datos, responde **«Producto no reconocido»** en lugar de mostrar una ficha equivocada.

Pensada para personas con baja visión o adultos mayores. Proyecto Integrador de Visión por Computadora.

**Entregables** (en `docs/entrega/`): informe técnico (`informe_tecnico.pdf`, 28 páginas), informe ejecutivo (`informe_ejecutivo.pdf`, 5 páginas) y presentación (`presentacion.pptx` y `presentacion.pdf`: 10 diapositivas en lenguaje simple, con notas del orador). Guion de la exposición en `docs/guion_presentacion.md` y guía de defensa en `docs/guia_defensa.md`.

## Resultados (prueba: sesión nunca vista + 108 objetos ajenos)

| Modelo | Exactitud sin umbral | Exactitud del sistema | F1 macro del sistema | Rechazo de ajenos | AUROC | Latencia CPU |
|---|---:|---:|---:|---:|---:|---:|
| **DINOv2 ViT-S/14 + kNN (app)** | **100 %** | **98,8 %** | **0,971** | **94,4 %** | 0,985 | 13 ms |
| DINOv2 + prototipo | 100 % | 95,3 % | 0,949 | 93,5 % | 0,984 | 13 ms |
| MobileNetV3-L con *fine-tuning* (línea base) | 92,9 % | 84,1 % | 0,840 | 84,3 % | 0,927 | 4 ms |

- **0 fichas equivocadas** entre productos propios, también con poca luz, sobreexposición, desenfoque, oclusión, rotación, ruido o baja resolución: lo que no reconoce, lo rechaza.
- Rechaza el 100 % de los objetos cotidianos ajenos y el 84,6 % de los «negativos difíciles» de la misma categoría (otras tazas, auriculares, zapatillas, cajas de cereal).
- IC 95 % (Wilson): exactitud del sistema [95,8 %; 99,7 %], rechazo [88,4 %; 97,4 %].
- Detalle completo en `results/resumen.md` y `results/experimentos/experimentos.md`.

## Arquitectura

![Arquitectura](docs/figuras/arquitectura.png)

| Requisito | Dónde se cumple |
|---|---|
| R1 · 5 productos de un entorno | AirPods Max, cereal Zucaritas, llave del auto, taza y zapatilla On (`data/fotos/<producto>/`); lo controla `run.py verificar` |
| R2 · Foto con la cámara | `app/static/app.js`: cámara en vivo (`getUserMedia`), cámara nativa (`capture`) o subir imagen |
| R3 · Modelo de visión | `src/reconocedor.py`: DINOv2 + similitud coseno kNN (k = 3) en ONNX Runtime; línea base MobileNetV3 en `src/entrenar.py` |
| R4 · Ficha ≥ 3 campos | `fichas/productos.json` (4 campos por producto), validada con `fichas/esquema.json` |
| R5 · Confianza y umbral | `src/umbral.py` (calibración en validación, τ = 0,625); la app muestra la confianza con la marca del umbral |
| R6 · Retorno | Botón **«Escanear otro producto»**, o las teclas Espacio y Esc |
| R7 · Dataset propio | 648 fotos en 3 sesiones (`docs/protocolo_captura.md`); división por sesión en `src/datos.py` |
| Accesibilidad | Lectura en voz alta (Web Speech API), vibración, `aria-live` y letra grande |

## Modo presentación (un solo comando)

Para la demo en vivo, un solo comando prepara todo: carga el modelo, hace un autotest, levanta el servidor HTTPS, muestra un **código QR** para abrir la app desde el celular y evita que la compu se suspenda. La primera vez instala lo necesario.

```bash
./presentar.command
```

En Windows: doble clic en `presentar.bat`. El guion de la demo, el ensayo y los planes B y C están en [docs/demo_en_vivo.md](docs/demo_en_vivo.md).

## Cómo ejecutarlo (5 minutos)

Requiere **Python 3.10 a 3.13** y **Git**. Los modelos ya entrenados vienen en `models/`, así que para usar la app **no hace falta entrenar ni tener las fotos**. La instalación mínima no incluye PyTorch y ocupa unos 160 MB.

**macOS / Linux**

```bash
git clone https://github.com/Wylewis/reconocimiento-objetos-hogar.git
```

```bash
cd reconocimiento-objetos-hogar
```

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements-app.txt
```

```bash
.venv/bin/python run.py app --https
```

**Windows** (PowerShell o CMD)

```bat
git clone https://github.com/Wylewis/reconocimiento-objetos-hogar.git
cd reconocimiento-objetos-hogar
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements-app.txt
.venv\Scripts\python run.py app --https
```

La terminal muestra dos direcciones:

- **En la computadora:** abrir <https://localhost:8000>. El navegador avisa que el certificado no es de confianza, porque es autofirmado: elegir «Configuración avanzada» → «Continuar».
- **En el celular**, conectado a la **misma red Wi-Fi**: abrir la dirección `https://192.168.x.x:8000` que muestra la terminal y aceptar la misma advertencia. Ahí aparece la cámara en vivo con el recuadro guía.
- En Windows, la primera vez el firewall pregunta si Python puede usar la red: elegir **«Redes privadas»**. Si no, el celular no llega a la computadora.
- Sin `--https` también funciona (`http://...:8000`), pero el celular no muestra la vista en vivo: abre la cámara nativa con el botón «Abrir cámara».
- Para detener la app: `Ctrl + C` en la terminal.

**Probar sin cámara:** en la pantalla de la cámara, «Subir imagen» acepta cualquier foto, por ejemplo las de `data/desconocidos_externos/`, que la app debe rechazar.

## Instalación completa (para entrenar y reproducir los resultados)

Se probó con Python 3.12 en macOS con Apple Silicon, con torch 2.15, timm 1.0, onnxruntime 1.32 y fastapi 0.165. Con una GPU NVIDIA, el código usa CUDA solo.

```bash
.venv/bin/pip install -r requirements.txt
```

La primera vez se descargan de Hugging Face los pesos preentrenados de DINOv2 (~90 MB) y MobileNetV3 (~20 MB).

## Uso

**Pipeline completo**, que requiere las fotos en `data/fotos/`:

```bash
.venv/bin/python run.py todo
```

| Comando | Qué hace | Salidas |
|---|---|---|
| `run.py verificar` | Revisa fotos y fichas, divide por sesiones sin fuga y detecta duplicados (MD5) | `data/splits.csv`, `results/dataset_conteo.*` |
| `run.py entrenar` | Galería DINOv2, *fine-tuning* de MobileNetV3 y calibración de umbrales en validación (`--solo embeddings` rehace solo la galería) | `models/`, `results/curvas_*.png`, `results/umbral_*.png` |
| `run.py exportar` | ONNX FP32 e INT8, verificación contra PyTorch y latencia en CPU | `models/*/modelo_*.onnx`, `results/latencia.*` |
| `run.py evaluar` | Métricas en prueba, matrices de confusión, rechazo por origen, robustez, errores y comparación | `results/metricas.json`, `results/resumen.md`, figuras |
| `run.py experimentos` | Comparación de 4 extractores congelados, ablación de *k*, curva de aprendizaje y t-SNE | `results/experimentos/` |

**Scripts auxiliares** (`scripts/`):

| Script | Qué hace |
|---|---|
| `desconocidos_externos.py` | Arma `data/desconocidos_externos/` con 226 objetos ajenos de Caltech-256 (CC BY 4.0) |
| `diagramas.py` | Diagramas de arquitectura y del pipeline (`docs/figuras/`) |
| `capturas.py` | Capturas de la app en tamaño de celular, con una cámara simulada (Playwright) |
| `generar_documentos.py` | Informes `.md` → `.docx` y `.pdf` (Arial 11, interlineado 1,15), con índice y números de página |

Los scripts de documentación usan dependencias opcionales: `pip install -r requirements-docs.txt`, más `pandoc` y LibreOffice instalados en el sistema.

**Agregar un objeto:** sumar 10 a 20 fotos o más en `data/fotos/<Nuevo>/sesion1/` (y algunas en `sesion2` y `sesion3` para medir), agregar su ficha en `fichas/productos.json` y correr `run.py verificar` y `run.py entrenar --solo embeddings`. No hace falta reentrenar ninguna red.

## Decisiones técnicas

- **Modelo de la app:** DINOv2 ViT-S/14, preentrenado de forma autosupervisada y **congelado**. Cada foto de la sesión 1 se convierte en un vector normalizado de 384 dimensiones: la galería, de 295 fotos. Una foto nueva se asigna al producto cuyos 3 vecinos más parecidos tienen mayor similitud coseno promedio.
- **Línea base:** MobileNetV3-Large preentrenado en ImageNet. Se entrena la cabeza nueva durante 4 épocas y después toda la red, 20 épocas en total, con aumento de datos sin volteo horizontal.
- **Umbral:** se elige en validación (sesión 2 + 118 ajenos), maximizando J = (productos aceptados y bien clasificados + ajenos rechazados) / 2. La prueba nunca se usa para decidir nada.
- **Sin fuga de datos:** la división es por sesión completa (1 = galería o entrenamiento, 2 = validación, 3 = prueba) y hay control de duplicados por hash MD5.
- **Despliegue:** ONNX Runtime en CPU, sin PyTorch. La cuantización INT8 se adopta solo si conserva ≥ 99 % de las decisiones en validación y es más rápida. En este equipo no se cumplió, así que la app usa FP32.
- **Mismo preprocesamiento** en entrenamiento, evaluación y app (`src/datos.py`): orientación EXIF, 512 px y recorte central de 224 × 224. Así, las métricas reflejan lo que ve el usuario.

## Estructura

```
├── run.py                 # punto de entrada (verificar | entrenar | exportar | evaluar | experimentos | todo | app | presentar)
├── presentar.command      # modo presentación en un solo comando (macOS/Linux); presentar.bat en Windows
├── config.yaml            # rutas, hiperparámetros, umbral, opciones de la app
├── src/                   # datos, modelos, entrenamiento, umbral, evaluación, experimentos, exportación
├── app/                   # servidor FastAPI + interfaz web (HTML/CSS/JS) + modo presentación
├── fichas/                # base de fichas (JSON) y su esquema
├── data/fotos/            # dataset propio (no se sube al repositorio; ver Reproducibilidad)
├── data/desconocidos_externos/  # 226 objetos ajenos de Caltech-256 (CC BY 4.0)
├── models/                # galería, pesos y modelos ONNX entrenados
├── results/               # métricas y figuras
├── scripts/               # objetos ajenos, diagramas, capturas y generación de documentos
└── docs/                  # informes (.md), figuras, protocolo de captura, guion, guía de defensa y entregables
```

## Reproducibilidad

- Semilla fija (`config.yaml → datos.semilla`). La división por sesiones es determinista y queda registrada en `data/splits.csv`.
- `models/` contiene todo lo necesario para correr la app sin volver a entrenar.
- Las 648 fotos propias (1,3 GB) no se suben al repositorio, por su tamaño y porque muestran el interior de la casa del autor. Están disponibles a pedido para la evaluación, y `data/splits.csv` registra cada archivo con su clase, su sesión y su conjunto. Con las fotos en `data/fotos/`, `run.py todo` regenera todos los resultados.

## Ética, privacidad y licencias

- Fotos propias tomadas por el autor, **sin personas**. La app no guarda las fotos que recibe: se procesan en memoria y no salen de la red local.
- Objetos ajenos: Caltech-256 (Griffin, Holub y Perona, 2007), CC BY 4.0. Se excluyeron 5 imágenes con personas identificables (ver `data/desconocidos_externos/LEEME.md`).
- DINOv2 (Meta AI): código y pesos bajo licencia Apache 2.0. timm: Apache 2.0. MobileNetV3 y ResNet-50: pesos preentrenados en ImageNet, para uso académico.
- PyTorch (BSD-3), ONNX Runtime (MIT), FastAPI (MIT).

## Problemas frecuentes

| Problema | Solución |
|---|---|
| La cámara en vivo no aparece en el celular | Usar `--https` (o `presentar.command`) o tocar «Abrir cámara» (cámara nativa) |
| El celular no abre la página | El Wi-Fi puede aislar a los dispositivos: compartir internet desde el celular, conectar la compu a esa red y volver a ejecutar |
| `verificar` avisa «una sola sesión» | Separar las fotos en `sesion1/`, `sesion2/` y `sesion3/` |
| Muchos «no reconocido» en la demo | Sumar a `sesion1` fotos tomadas en las condiciones de la demo y correr `run.py entrenar --solo embeddings` |
| Error al leer HEIC | `pip install pillow-heif` (ya está en `requirements.txt`) |
