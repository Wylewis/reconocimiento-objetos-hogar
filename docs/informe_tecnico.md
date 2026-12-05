---
title: "Reconocimiento visual de objetos personales del hogar con embeddings autosupervisados"
subtitle: "Aplicación web que identifica cinco objetos desde una foto, despliega su ficha y rechaza objetos desconocidos"
author: "Diego Lewensztain · Visión por Computadora · Proyecto Integrador"
date: "Diciembre de 2026"
lang: es
---

**Índice**

<!-- INDICE -->

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## Resumen

Las personas con baja visión y los adultos mayores tienen dificultades para identificar objetos personales que no tienen etiquetas legibles ni códigos de barras. Este trabajo desarrolla y evalúa una aplicación web que, a partir de una foto tomada con la cámara del celular, reconoce cinco objetos de un hogar: auriculares AirPods Max, una caja de cereal, la llave del auto, una taza y una zapatilla. La app muestra la ficha del objeto (descripción, especificaciones, ubicación habitual y cuidados), puede leerla en voz alta y responde «producto no reconocido» cuando la confianza no alcanza un umbral calibrado con datos. El enfoque principal usa embeddings de **DINOv2 ViT-S/14** congelado y clasificación por similitud coseno con los *k* vecinos más cercanos (k = 3). Se compara con una línea base **MobileNetV3-Large** ajustada por *fine-tuning*. El dataset propio tiene 648 fotos en tres sesiones independientes (entrenamiento, validación y prueba). Para calibrar el rechazo se usaron además 226 objetos ajenos de Caltech-256, incluidos negativos difíciles como otras tazas, zapatillas y auriculares. En la sesión de prueba, nunca vista durante el desarrollo, el sistema clasifica bien el 100 % de los productos (F1 macro 1,00), acepta correctamente el 98,8 % con el umbral, rechaza el 94,4 % de los objetos ajenos (AUROC 0,985) y nunca muestra la ficha de otro producto. El modelo tarda 13 ms por foto en CPU. La línea base alcanza 92,9 % de exactitud y 84,3 % de rechazo.

**Palabras clave:** visión por computadora, reconocimiento de instancias, DINOv2, embeddings, k vecinos más cercanos, reconocimiento en conjunto abierto, accesibilidad.

## 1. Formulación del problema y objetivos (C1)

### 1.1 Entorno y usuario

**Entorno:** el hogar del autor, en particular los lugares donde se apoyan y guardan objetos de uso diario: escritorio, cocina, entrada y alacena.

**Usuario:** una persona con baja visión o un adulto mayor que vive en esa casa. También puede ser alguien que lo cuida.

**Situación de uso:** el usuario tiene un objeto en la mano o sobre una mesa y necesita confirmar qué es, dónde se guarda y cómo cuidarlo. Para eso le saca una foto con el celular, y la app le responde en pantalla con letra grande y, si quiere, en voz alta.

Según la Organización Mundial de la Salud, al menos 2200 millones de personas tienen algún deterioro de la visión de cerca o de lejos (World Health Organization [WHO], 2019), y su prevalencia aumenta con la edad.

### 1.2 Problema y justificación

Muchos objetos personales **no tienen nada escrito que se pueda leer** ni un código para escanear. Por ejemplo, una llave de auto, unos auriculares o una taza. Otros sí lo tienen, como la caja de cereal, pero en letra chica.

Una persona con baja visión hoy los identifica por tacto, cuando la forma lo permite, o pidiendo ayuda. Eso le resta autonomía y la expone a errores, como guardar el objeto en otro lugar o no saber cómo cuidarlo.

Las aplicaciones de asistencia existentes tienen dos limitaciones para este caso:

- Seeing AI (Microsoft, s. f.), Lookout (Google, s. f.-b) y Google Lens (Google, s. f.-a) describen **categorías genéricas** («una taza») y en buena parte dependen de servicios en la nube. No dicen «*tu* taza, que va en la repisa de la cocina».
- Be My Eyes depende de un voluntario humano disponible.

Una foto resuelve el problema mejor que buscar por nombre: el usuario justamente **no sabe** qué objeto tiene, y no hace falta pegar etiquetas ni códigos en cada objeto. El problema técnico es de **reconocimiento de instancias en conjunto abierto**: hay que distinguir *estos* cinco objetos concretos de cualquier otro objeto de la casa, incluidos otros muy parecidos de la misma categoría.

### 1.3 Objetivos

**Objetivo general.** Desarrollar y evaluar una aplicación web que, a partir de una foto tomada con la cámara del celular, identifique cuál de cinco objetos personales del hogar aparece, despliegue su ficha de características y rechace los objetos que no son ninguno de los cinco.

Los objetivos específicos se miden en un **conjunto de prueba independiente**, formado por una sesión de fotos no usada para entrenar ni para ajustar:

| # | Objetivo específico | Métrica y meta |
|---|---|---|
| OE1 | Construir un dataset propio, variado y sin fuga entre conjuntos | ≥ 30 fotos por producto en 3 sesiones distintas; ninguna foto repetida entre conjuntos |
| OE2 | Reconocer correctamente los cinco objetos | Exactitud ≥ 90 % y F1 macro ≥ 0,90 |
| OE3 | Rechazar objetos que no son ninguno de los cinco | Rechazo de desconocidos ≥ 80 %, con falso rechazo ≤ 10 % |
| OE4 | Responder rápido | Latencia del modelo < 200 ms por foto en CPU; respuesta total < 2 s |
| OE5 | Justificar el enfoque frente a alternativas | Comparación con una línea base entrenada (MobileNetV3) y con otros extractores |
| OE6 | No mostrar fichas equivocadas en condiciones degradadas | ≤ 5 % de fichas equivocadas con poca luz, desenfoque, oclusión, rotación, ruido o baja resolución |

: Tabla 1. Objetivos específicos y metas.

### 1.4 Alcance y supuestos

- Se reconoce **un objeto por foto**, aproximadamente centrado en el recuadro guía. Localizar varios objetos a la vez requeriría un detector.
- Los cinco productos son **instancias concretas**: el sistema reconoce *estos* auriculares, no cualquier auricular.
- La inferencia corre en un servidor local (la computadora del hogar), al que el celular se conecta por Wi-Fi. No se envían fotos a servicios externos.
- Fuera de alcance: lectura de texto (OCR), códigos de barras, edición de fichas desde la app y el uso con lectores de pantalla del sistema operativo más allá de las etiquetas de accesibilidad básicas.

## 2. Marco teórico y estado del arte (C2)

### 2.1 Redes neuronales convolucionales

Una red convolucional (CNN) procesa la imagen con filtros pequeños que se deslizan sobre ella. Para una entrada $X$ con $C$ canales y un filtro $W$ de tamaño $k \times k$, la salida en la posición $(i, j)$ es

$$Y_{i,j} = \sigma\Big(b + \sum_{c=1}^{C}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} W_{c,u,v}\, X_{c,\, i+u,\, j+v}\Big),$$

donde $\sigma$ es una activación no lineal, como ReLU o *hard-swish*. Compartir los pesos en todas las posiciones da **equivariancia a la traslación** y reduce los parámetros frente a una red densa (LeCun et al., 1998). Al apilar capas, las primeras detectan bordes y texturas y las profundas detectan partes y objetos. Las conexiones residuales permiten entrenar redes muy profundas como ResNet-50 (He et al., 2016).

**MobileNetV3** (Howard et al., 2019) es una CNN para dispositivos móviles:

- Usa convoluciones separables en profundidad, que factorizan una convolución $k\times k\times C_{in}\times C_{out}$ en una convolución por canal más una de $1\times1$. Eso reduce el cómputo entre 8 y 9 veces.
- Agrega bloques *squeeze-and-excitation* y la activación *hard-swish*.
- Su arquitectura se obtuvo por búsqueda automática (NAS).

La versión Large tiene 5,4 M de parámetros con la cabeza de ImageNet (4,2 M con la cabeza de 5 clases de este trabajo) y alcanza 75 % de exactitud top-1 en ImageNet.

### 2.2 Vision Transformers y autoatención

El Vision Transformer (ViT) (Dosovitskiy et al., 2021) prepara la imagen así:

1. La divide en parches de $P\times P$ píxeles (14 × 14 en DINOv2).
2. Proyecta cada parche linealmente a un vector de dimensión $d$ y le suma un embedding posicional.
3. Antepone un *token* de clase `[CLS]`.

La secuencia pasa por bloques transformer (Vaswani et al., 2017), cuyo núcleo es la **autoatención**:

$$\mathrm{Atención}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V, \qquad Q = XW_Q,\; K = XW_K,\; V = XW_V .$$

Cada parche pondera la información de todos los demás según la similitud entre consultas y claves. Así el modelo captura **relaciones globales** desde la primera capa, mientras que una CNN necesita apilar muchas capas para ampliar su campo receptivo. La salida del token `[CLS]` funciona como descriptor global de la imagen.

### 2.3 Transfer learning

Entrenar una red profunda desde cero requiere millones de imágenes. El *transfer learning* reutiliza una red preentrenada en un dataset grande, porque sus capas aprenden características genéricas que sirven para otras tareas (Yosinski et al., 2014). Tiene dos modalidades:

1. **Extracción de características:** la red queda congelada y su salida se usa como representación de la imagen. Es lo que hace el enfoque principal de este trabajo.
2. **Ajuste fino (*fine-tuning*):** se reemplaza la última capa por una nueva de $C$ salidas y se reentrena. Primero se entrena solo la cabeza y después toda la red con una tasa de aprendizaje menor, para no destruir lo aprendido. Es lo que hace la línea base.

### 2.4 Clasificación con softmax y entropía cruzada

Un clasificador produce *logits* $z \in \mathbb{R}^C$, y la función softmax los convierte en probabilidades:

$$p_c = \frac{e^{z_c}}{\sum_{j=1}^{C} e^{z_j}} .$$

El entrenamiento minimiza la **entropía cruzada** $\mathcal{L} = -\log p_y$ entre la etiqueta verdadera $y$ y la predicción. Se usa descenso por gradiente con AdamW (Loshchilov & Hutter, 2019). La probabilidad máxima $\max_c p_c$ sirve como confianza, pero las redes modernas tienden a estar **sobreconfiadas** (Guo et al., 2017): asignan probabilidades cercanas a 1 incluso a objetos que nunca vieron. Por eso el umbral de este trabajo se calibra con datos en lugar de fijarse a mano.

### 2.5 Aprendizaje autosupervisado: DINO y DINOv2

**DINO** (Caron et al., 2021) entrena un ViT sin etiquetas mediante **autodestilación**:

- Una red «estudiante» ve recortes parciales de una imagen.
- Una red «profesor», que es un promedio móvil de la estudiante, ve recortes globales de la misma imagen.
- La estudiante aprende a igualar la salida del profesor.

Así el modelo aprende que distintas vistas del mismo objeto deben tener la misma representación. Es justamente la invariancia a ángulo, escala e iluminación que necesita este proyecto.

**DINOv2** (Oquab et al., 2024) escala la idea a 142 millones de imágenes curadas (LVD-142M) y combina objetivos a nivel de imagen y de parche. Sus características funcionan sin ajuste fino en clasificación, recuperación de instancias y segmentación. Este trabajo usa la variante ViT-S/14, de 21,6 M de parámetros y embeddings de 384 dimensiones.

### 2.6 Reconocimiento por similitud de embeddings

En lugar de entrenar un clasificador, cada imagen $x$ se representa con un vector de norma 1, $e = f(x)/\lVert f(x)\rVert$. La **similitud coseno** entre dos imágenes es

$$\mathrm{sim}(a, b) = \frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert} = a\cdot b \quad (\text{con vectores normalizados}) \in [-1, 1].$$

Las fotos de entrenamiento forman una **galería** etiquetada. Para una consulta $q$, el puntaje de cada producto $c$ es el promedio de las $k$ mayores similitudes con sus fotos (k vecinos más cercanos, kNN):

$$s_c(q) = \frac{1}{k}\sum_{i\,\in\,\mathrm{top}\text{-}k(c)} q\cdot g_i ,\qquad \hat{c} = \arg\max_c s_c(q), \qquad \text{confianza} = s_{\hat{c}}(q).$$

Una variante usa un único **prototipo** por clase, el promedio normalizado de sus embeddings, como en las redes prototípicas de *few-shot learning* (Snell et al., 2017).

El enfoque tiene tres ventajas:

- Funciona con pocas fotos por clase.
- No requiere entrenamiento.
- Permite **agregar un objeto nuevo sin reentrenar**: alcanza con sumar sus fotos a la galería.

### 2.7 Reconocimiento en conjunto abierto y umbral de rechazo

Un clasificador tradicional siempre elige una de las $C$ clases, aunque la foto muestre otro objeto. El **reconocimiento en conjunto abierto** (*open-set recognition*) agrega la opción de rechazar entradas desconocidas (Geng et al., 2021).

La línea base más simple, y muy efectiva, es umbralizar la confianza máxima (Hendrycks & Gimpel, 2017): si la confianza es menor que $\tau$, la salida es «no reconocido». En este trabajo $\tau$ se elige en el conjunto de **validación**, que incluye objetos ajenos, maximizando

$$J(\tau) = \tfrac{1}{2}\big[\,\text{TPR}_{\text{conocidos}}(\tau) + \text{TNR}_{\text{desconocidos}}(\tau)\,\big],$$

donde:

- $\text{TPR}_{\text{conocidos}}$ es la fracción de productos aceptados **y** bien clasificados.
- $\text{TNR}_{\text{desconocidos}}$ es la fracción de objetos ajenos rechazados.

$J$ es una variante del índice de Youden (Youden, 1950), que pesa igual los dos tipos de error. Para medir la separación independientemente del umbral se informa además el **AUROC**: la probabilidad de que un producto conocido reciba más confianza que un objeto ajeno.

### 2.8 Optimización para el despliegue

**ONNX** (Open Neural Network Exchange) es un formato estándar de grafos de redes neuronales. **ONNX Runtime** los ejecuta con optimizaciones de grafo, como la fusión de operadores y el plegado de constantes, sin depender de PyTorch (ONNX Runtime developers, 2021).

La **cuantización** representa los pesos con enteros de 8 bits en lugar de flotantes de 32 bits. El modelo ocupa cuatro veces menos y la aritmética entera puede ser más rápida (Jacob et al., 2018), a cambio de un posible error numérico. Por eso hay que verificar que no cambie las decisiones del sistema.

### 2.9 Métricas de evaluación

Sean $TP_c$, $FP_c$ y $FN_c$ los verdaderos positivos, falsos positivos y falsos negativos de la clase $c$:

- **Exactitud:** fracción de predicciones correctas.
- **Precisión** $P_c = TP_c/(TP_c+FP_c)$, **sensibilidad** (*recall*) $R_c = TP_c/(TP_c+FN_c)$ y $F1_c = 2P_cR_c/(P_c+R_c)$.
- **F1 macro:** promedio simple de $F1_c$ entre clases. Pesa igual a todas, aunque tengan distinta cantidad de fotos.
- **Matriz de confusión:** cuenta cuántas fotos de cada clase real se predijeron como cada clase. Este trabajo le agrega la fila «desconocido» y la columna «no reconocido».
- **Tasa de rechazo de desconocidos, tasa de falso rechazo** (productos válidos rechazados) y **AUROC**.
- **Latencia:** tiempo por foto (mediana y percentil 95).

Este trabajo informa dos niveles de métricas:

- **Sin umbral:** ¿la red elige bien entre los cinco productos?
- **Del sistema, con umbral:** lo que realmente ve el usuario.

### 2.10 Estado del arte y trabajos relacionados

| Trabajo o solución | Enfoque | Datos que requiere | ¿Rechaza desconocidos? | Relación con este proyecto |
|---|---|---|---|---|
| Google Lens (Google, s. f.-a) | Búsqueda visual a gran escala con embeddings y detección, en la nube | Miles de millones de imágenes indexadas | Devuelve resultados parecidos, sin rechazo explícito | Misma idea de consulta por foto, pero genérica y dependiente de un servicio externo |
| Seeing AI (Microsoft, s. f.) y Lookout (Google, s. f.-b) | Apps de asistencia para baja visión: describen escenas, leen texto y reconocen categorías | Modelos generales; parte del proceso en la nube | No distinguen *tu* objeto de otro de la misma categoría | Mismo usuario. Este trabajo agrega reconocimiento de instancias personales, fichas propias y ejecución local |
| Reconocimiento de productos en retail (Wei et al., 2020; Peng et al., 2020, RP2K) | CNN supervisadas de grano fino, con miles de clases y cientos de miles de fotos | Datasets masivos etiquetados | Rara vez se evalúa | Muestra los desafíos centrales: productos parecidos, cambios de luz y pocas fotos por clase |
| Redes prototípicas (Snell et al., 2017) | Embeddings más distancia al prototipo de cada clase | Pocas imágenes por clase | No de forma nativa | Base de la variante «prototipo», comparada con kNN |
| DINOv2 (Oquab et al., 2024) | Características autosupervisadas congeladas y similitud coseno | Solo la galería | Con umbral sobre la similitud | **Enfoque principal** |
| CLIP (Radford et al., 2021) | Embeddings imagen–texto entrenados con 400 M de pares | Ninguno; permite consultas por texto | Con umbral | Alternativa válida para R3. Se prefirió DINOv2 porque su objetivo de entrenamiento privilegia la similitud visual entre instancias |
| MobileNetV3 (Howard et al., 2019) y YOLO | Clasificación ligera; detección en tiempo real | Fotos etiquetadas (YOLO, además, con cajas) | Solo con umbral | MobileNetV3 es la **línea base**. YOLO no se usó porque exige etiquetar cajas y el problema es de un objeto por foto |

: Tabla 2. Trabajos y soluciones relacionadas.

**Brecha que aborda el trabajo.** Las apps de asistencia reconocen categorías y dependen de la nube. Los trabajos de retail suponen datasets enormes. Este proyecto muestra que, para un inventario pequeño de objetos personales, alcanzan unas decenas de fotos propias más un modelo autosupervisado congelado para:

- reconocer las instancias con alta exactitud;
- rechazar objetos ajenos, incluso parecidos, con un umbral calibrado;
- responder en milisegundos en una CPU doméstica.

## 3. Productos y base de características (C3)

### 3.1 Selección de productos

Los cinco objetos se eligieron por tres criterios:

1. **Relevancia para el usuario:** son objetos de uso diario que se pierden o se confunden con facilidad.
2. **Variedad visual:** cubren materiales metálicos, de cartón, cerámica, tela y plástico, y formas planas, cilíndricas y articuladas.
3. **Capacidad de poner a prueba el modelo** con objetos parecidos.

Como el reconocimiento es de instancias, la prueba más exigente no es distinguir los cinco entre sí sino distinguir cada uno de **otros objetos de su misma categoría**: otra taza, otros auriculares, otra zapatilla, otra caja de cereal. Por eso se armó un conjunto de **negativos difíciles** para cada producto (sección 4.3).

| id | Objeto | Por qué se eligió | Objetos parecidos usados para ponerlo a prueba |
|---|---|---|---|
| Airpods | Auriculares Apple AirPods Max (gris) | Objeto caro y de uso diario; metálico y reflectante, con forma que cambia según se apoye | 8 fotos de otros auriculares *over-ear* y 8 de iPods (Caltech-256) |
| Cereal | Caja de Zucaritas Family Pack (260 g) | Envase con texto e imagen; prueba la ficha nutricional | 9 cajas de otros cereales |
| Llave | Llave inteligente del auto con dos llaves metálicas | Objeto chico que se pierde seguido; parecido a otros llaveros y controles | 10 navajas multiuso y otros objetos chicos de mano |
| Taza | Taza de cerámica crema con asa caramelo | Objeto con muchas «gemelas» en cualquier casa | 9 tazas, 10 jarros y 9 teteras |
| Zapatilla | Zapatilla On Cloud negra | Objeto deformable que se ve distinto de frente, de costado y desde arriba | 10 zapatillas y 8 zapatillas de tenis |

: Tabla 3. Productos seleccionados y objetos parecidos usados para ponerlos a prueba.

La similitud coseno entre los prototipos DINOv2 de los cinco productos confirma que entre ellos no hay pares difíciles:

- El par más parecido es AirPods–Llave (0,23), seguido de Llave–Zapatilla (0,23). Los tres comparten superficies negras y metálicas.
- En cambio, las fotos de prueba de cada producto alcanzan similitudes de 0,61 a 0,93 con su propia galería.

En cambio, los negativos de la misma categoría quedan mucho más cerca (Tabla 4). Son los verdaderos «pares parecidos» de este problema.

| Categoría ajena (Caltech-256) | Máxima similitud con un producto | Producto más cercano | Aceptadas por error (val. + prueba) |
|---|---:|---|---:|
| Auriculares *over-ear* | 0,764 | AirPods Max | 4 de 8 |
| Zapatillas | 0,747 | Zapatilla On | 5 de 10 |
| Cajas de cereal | 0,716 | Zucaritas | 2 de 9 |
| Tazas | 0,664 | Taza | 1 de 9 |
| Zapatillas de tenis | 0,664 | Zapatilla On | 1 de 8 |
| Jarros, iPods, teteras, navajas | ≤ 0,514 | — | 0 de 37 |
| 16 categorías cotidianas (mouse, lata, cuchara…) | ≤ 0,470 | — | 0 de 150 |

: Tabla 4. Negativos más cercanos a cada producto con el modelo final (umbral τ = 0,625).

### 3.2 Estructura de la base de fichas

Las fichas se guardan en `fichas/productos.json`, que se valida contra el esquema JSON `fichas/esquema.json`. Cada producto tiene tres elementos:

- un `id` que coincide con la etiqueta de clase y con la carpeta de fotos;
- un `nombre` visible;
- un diccionario `campos` con **cuatro entradas**, que la app muestra en orden.

```json
{
  "entorno": "Objetos cotidianos de casa",
  "productos": [
    { "id": "Cereal",
      "nombre": "Cereal Kellogg's Zucaritas (Family Pack)",
      "campos": {
        "Descripción": "Hojuelas de maíz azucaradas con vitaminas y minerales...",
        "Información nutricional": "Contenido neto: 260 g...",
        "Ubicación habitual": "Alacena de la cocina.",
        "Conservación": "Después de abrir, cerrar bien la bolsa interna..." } }
  ]
}
```

Los campos responden a lo que necesita el usuario de baja visión:

- **Descripción:** confirma qué objeto es con palabras que se pueden escuchar.
- **Especificaciones o información nutricional:** datos que no puede leer en el objeto.
- **Ubicación habitual:** dónde guardarlo para volver a encontrarlo.
- **Cuidado y mantenimiento o conservación:** cómo usarlo sin dañarlo.

Separar fichas y modelo permite actualizar la información sin reentrenar.

## 4. Dataset de imágenes (C4)

### 4.1 Protocolo de captura

Todas las fotos de los productos las tomó el autor con un iPhone 14 Pro, como lo registra el EXIF de las 648 fotos, siguiendo `docs/protocolo_captura.md`. Cada producto se fotografió en **tres sesiones independientes**, que difieren en superficie, fondo e iluminación; la galería, además, se tomó tres semanas antes que las otras dos. En cada sesión se variaron:

- el ángulo: frente, laterales, cenital y oblicuo a 45°;
- la distancia: el objeto ocupa entre el 30 % y el 90 % del cuadro;
- la posición del objeto: parado, acostado o girado.

| Sesión | Fecha y hora (EXIF) | Superficie y fondo | Iluminación | Uso | Fotos |
|---|---|---|---|---|---:|
| sesion1 | 13/11/2026, 11:52–12:02 | Mesa de madera oscura | Luz natural de día | Entrenamiento (galería) | 295 |
| sesion2 | 04/12/2026, 23:09–23:35 | Mesada de granito negro, muy reflectante | Luz artificial de noche | Validación (umbral) | 183 |
| sesion3 | 04/12/2026, 23:09–23:37 | Mesa blanca | Luz artificial de noche | **Prueba** | 170 |

: Tabla 5. Sesiones de captura.

Entre la galería y la prueba cambian a la vez el fondo, el tipo de luz (natural frente a artificial) y la fecha, tres semanas después. Es un cambio de dominio real, no simulado.

### 4.2 División sin fuga de datos y conteo

La división se hace **por sesión completa**, no foto por foto: la sesión 1 va a entrenamiento, la 2 a validación y la 3 a prueba. Con una división aleatoria, fotos casi idénticas tomadas con segundos de diferencia quedarían a la vez en entrenamiento y en prueba, e inflarían las métricas. El script `verificar` además calcula el hash MD5 de cada archivo y frena el proceso si encuentra la misma foto en dos conjuntos. No hubo ningún caso.

| Producto | Entrenamiento | Validación | Prueba | Total |
|---|---:|---:|---:|---:|
| AirPods Max | 66 | 30 | 27 | 123 |
| Cereal | 56 | 49 | 47 | 152 |
| Llave | 57 | 33 | 30 | 120 |
| Taza | 47 | 41 | 40 | 128 |
| Zapatilla | 69 | 30 | 26 | 125 |
| **Total productos** | **295** | **183** | **170** | **648** |
| Objetos ajenos (Caltech-256) | 0 | 118 | 108 | 226 |

: Tabla 6. Conteo de fotos por clase y conjunto.

### 4.3 Objetos desconocidos

Para calibrar el umbral y medir el rechazo (R5, OE3) se necesitan fotos de objetos que **no** son ninguno de los cinco. Se tomaron 226 imágenes de **Caltech-256** (Griffin et al., 2007), con licencia CC BY 4.0, en dos grupos:

- **9 categorías de negativos difíciles** (`dificil_*`): de la misma clase que los productos (Tabla 4).
- **16 categorías de objetos cotidianos del hogar** (`cotidiano_*`): mouse, teclado, calculadora, lata, botella, cuchara, sartén, tostadora, medias, anteojos, reloj, linterna, lamparita, paraguas, peluche y CD.

Estas imágenes **no se usan para entrenar**. Dentro de cada categoría se alternan entre validación (elegir τ) y prueba (medir el rechazo). Como cada foto muestra un objeto distinto, los dos conjuntos no comparten objetos.

Se usaron fotos externas porque reunir decenas de negativos difíciles reales, como otras tazas, auriculares o zapatillas, no es viable en una sola casa. El pipeline también acepta desconocidos propios en `data/fotos/_desconocidos/` y, si los hay, informa su tasa de rechazo por separado. Por privacidad se revisaron todas las imágenes y se **excluyeron 5 que mostraban personas identificables**. El script `scripts/desconocidos_externos.py` regenera el conjunto.

### 4.4 Aumento de datos

El aumento de datos se aplica **solo al entrenar la línea base**, con transformaciones aleatorias en cada época que simulan la variación real de la captura. El enfoque principal no se entrena, así que no lo necesita: la invariancia viene del preentrenamiento autosupervisado de DINOv2, que justamente aprende a igualar recortes y vistas aumentadas de la misma imagen.

| Transformación | Parámetros | Qué simula |
|---|---|---|
| Recorte y escala aleatorios | 40–100 % del área, relación 3:4 a 4:3 | Distancia y encuadre |
| Rotación | ±20° (p = 0,5) | Celular inclinado |
| Perspectiva | Distorsión 0,2 (p = 0,3) | Ángulo oblicuo |
| Variación de color | Brillo y contraste ±40 %, saturación ±30 %, tono ±3 % | Iluminación y balance de blancos |
| Desenfoque gaussiano | σ entre 0,1 y 2 (p = 0,2) | Foto movida o fuera de foco |
| Volteo horizontal | **Desactivado** | Invertiría textos y logos, como «Zucaritas» o el logo de On, que nunca aparecen así |

: Tabla 7. Aumento de datos de la línea base.

Como el dataset es chico, cada época recorre el conjunto de entrenamiento tres veces con aumentos distintos, para tener al menos 20 pasos de optimización por época.

## 5. Modelo de reconocimiento (C5)

### 5.1 Elección de la arquitectura

| Alternativa | Ventajas | Desventajas | Decisión |
|---|---|---|---|
| CNN con *fine-tuning* (MobileNetV3) | Liviana y rápida; estándar en la industria | Hay que reentrenar para agregar objetos; con ~60 fotos por clase se adapta al fondo de la sesión de entrenamiento; softmax sobreconfiado | **Línea base** |
| ViT con *fine-tuning* | Alta exactitud con muchos datos | Con ~60 fotos por clase se sobreajusta con facilidad | Descartada |
| Detección (YOLO) | Localiza varios objetos | Requiere etiquetar cajas; el problema es de un objeto por foto | Descartada |
| **DINOv2 congelado + kNN coseno** | Sin entrenamiento; robusto a ángulo y luz; objetos nuevos sin reentrenar; rechazo natural por baja similitud | Modelo más pesado (21,6 M parámetros, 88 MB) | **Enfoque principal** |

: Tabla 8. Alternativas de modelo.

La decisión se validó experimentalmente con el mismo protocolo que el sistema final: galería de la sesión 1, umbral elegido en validación y medición en prueba. Se compararon cuatro extractores congelados con kNN (k = 3) y un clasificador lineal sobre DINOv2 (Tabla 9, Figura 1):

| Extractor (congelado) | Preentrenamiento | Método | Parám. | Sistema (con umbral) | Rechazo de ajenos | J prueba | AUROC |
|---|---|---|---:|---:|---:|---:|---:|
| **DINOv2 ViT-S/14** | Autosupervisado (LVD-142M) | kNN | 21,6 M | 98,8 % | **94,4 %** | **96,6 %** | 0,985 |
| MobileNetV3-L | Supervisado (ImageNet-1k) | kNN | 4,2 M | 100 % | 88,9 % | 94,4 % | 0,991 |
| DINOv2 ViT-S/14 | Autosupervisado | Regresión logística | 21,6 M | 100 % | 88,0 % | 94,0 % | 0,977 |
| ViT-S/16 (Steiner et al., 2022) | Supervisado (ImageNet-21k → 1k) | kNN | 21,7 M | 100 % | 86,1 % | 93,1 % | 0,983 |
| ResNet-50 (Wightman et al., 2021) | Supervisado (ImageNet-1k) | kNN | 23,5 M | 100 % | 83,3 % | 91,7 % | 0,972 |

: Tabla 9. Extractores congelados en prueba. La exactitud sin umbral es 100 % en todos los casos.

![Figura 1. Comparación de extractores congelados en prueba: exactitud del sistema, rechazo de objetos ajenos y su promedio J.](../results/experimentos/comparacion_extractores.png){width=92%}

La tabla deja tres conclusiones:

1. **Distinguir los cinco objetos entre sí es fácil para cualquier extractor moderno:** todos clasifican el 100 % sin umbral. Lo difícil es **rechazar objetos ajenos sin rechazar los propios**.
2. En ese balance, DINOv2 + kNN obtiene el **mejor J en prueba**, con 94,4 % de rechazo frente a 83–89 % de los extractores supervisados. Coincide con la teoría: el objetivo autosupervisado de DINOv2 premia distinguir imágenes individuales, mientras que el entrenamiento supervisado en ImageNet agrupa todo lo que es «una taza» o «una zapatilla» (Oquab et al., 2024).
3. kNN rechaza mejor que la regresión logística sobre los mismos embeddings: la probabilidad softmax del clasificador lineal se mantiene alta lejos de los datos de entrenamiento, el fenómeno de sobreconfianza de la sección 2.4.

MobileNetV3 congelado tiene un AUROC algo mayor (0,991 frente a 0,985), pero con el umbral elegido en validación rechaza menos. Las diferencias de AUROC entre los extractores son pequeñas: con 108 objetos ajenos, cada foto mueve la tasa de rechazo en 0,9 puntos.

### 5.2 Preprocesamiento

El preprocesamiento es idéntico en entrenamiento, evaluación y app (`src/datos.py`), para evitar diferencias entre lo que se mide y lo que ve el usuario:

1. Se corrige la orientación EXIF, porque las fotos de celular se guardan rotadas.
2. Se reduce el lado mayor a 512 px. La app, además, reduce la foto a 1024 px antes de enviarla.
3. Se redimensiona el lado corto a 256 px y se recorta el cuadrado central de **224 × 224**, una proporción de 0,875. La app dibuja ese cuadrado como **recuadro guía** sobre la cámara, así que el usuario ve exactamente lo que analiza el modelo.
4. Se normaliza con la media y el desvío de ImageNet, los mismos del preentrenamiento: $x' = (x/255 - \mu)/\sigma$, con $\mu = (0{,}485;\ 0{,}456;\ 0{,}406)$ y $\sigma = (0{,}229;\ 0{,}224;\ 0{,}225)$.

DINOv2 usa parches de 14 px, así que 224 px dan una grilla de 16 × 16 parches. Los embeddings posicionales se interpolan a esa resolución.

### 5.3 Entrenamiento y ajuste

**DINOv2 + kNN.** No se reentrena. Se calculan los 295 embeddings de la sesión 1, que forman la galería (`galeria.npz`, 0,6 MB), y se fija $k = 3$ *a priori*. Promediar los tres vecinos más parecidos evita que una sola foto atípica decida el resultado.

La ablación de la Tabla 10 muestra que la elección de $k$ casi no importa: entre k = 1 y k = 10, J en prueba varía menos de 0,5 puntos, es decir, una o dos fotos. Se mantuvo k = 3 para no elegir hiperparámetros mirando la prueba. El prototipo por clase rechaza más productos propios (falso rechazo 4,7 %), porque un único promedio representa mal a un objeto que se ve muy distinto según el ángulo, como la zapatilla o los auriculares.

| Puntaje (DINOv2) | Umbral τ | Exactitud del sistema | Rechazo de ajenos | J prueba | AUROC |
|---|---:|---:|---:|---:|---:|
| kNN, k = 1 | 0,611 | 100 % | 93,5 % | 96,8 % | 0,988 |
| **kNN, k = 3 (app)** | **0,625** | **98,8 %** | **94,4 %** | **96,6 %** | **0,985** |
| kNN, k = 5 | 0,628 | 98,8 % | 94,4 % | 96,6 % | 0,983 |
| kNN, k = 10 | 0,602 | 98,2 % | 94,4 % | 96,3 % | 0,981 |
| Prototipo por clase | 0,585 | 95,3 % | 93,5 % | 94,4 % | 0,984 |

: Tabla 10. Ablación del puntaje.

**MobileNetV3 (línea base).** Se usó `mobilenetv3_large_100` de timm (Wightman, 2019) con pesos de ImageNet-1k y una cabeza nueva de 5 salidas:

| Hiperparámetro | Valor |
|---|---|
| Fase 1 (solo la cabeza) | 4 épocas con el *backbone* congelado; AdamW, lr = 1e-3 |
| Fase 2 (ajuste fino completo) | Hasta 20 épocas; lr del *backbone* = 1e-4, lr de la cabeza = 3,3e-4; programación coseno |
| Batch y *weight decay* | 32 y 1e-4 |
| Selección del modelo | Menor pérdida de validación; *early stopping* con paciencia 6 |
| Hardware | Apple M5 Pro (GPU por MPS); el código detecta CUDA automáticamente |

: Tabla 11. Hiperparámetros de la línea base.

![Figura 2. Curvas de pérdida y exactitud de MobileNetV3. La línea punteada marca el paso de la fase 1 (cabeza) a la fase 2 (red completa).](../results/curvas_clasificador.png){width=88%}

Al descongelar la red en la época 5, la exactitud de validación salta de 76,5 % a 94,0 %. El mejor modelo es el de la **época 10**, con pérdida de validación 0,120 y exactitud de validación 94,5 %. El *early stopping* cortó en la época 16.

La brecha entre entrenamiento (99,3 %) y validación (94,5 %) indica **sobreajuste a la sesión 1**. La red aprende también el fondo de madera y la luz de día, que no aparecen en las otras sesiones. Por eso termina por debajo de la propia MobileNetV3 congelada con kNN (Tabla 9): con tan pocas fotos, ajustar todos los pesos perjudica más de lo que ayuda.

### 5.4 Umbral de confianza

El umbral de cada variante se eligió en validación (sesión 2 más 118 objetos ajenos) maximizando $J$. Entre los umbrales empatados se toma el del medio, que deja más margen a ambos lados.

| Variante | τ | Conocidos aceptados y correctos (val.) | Ajenos rechazados (val.) | J validación |
|---|---:|---:|---:|---:|
| **DINOv2 + kNN** | **0,625** | 94,0 % | 94,1 % | **0,940** |
| DINOv2 + prototipo | 0,585 | 91,3 % | 94,9 % | 0,931 |
| MobileNetV3 *fine-tuning* (softmax) | 0,985 | 80,9 % | 89,0 % | 0,849 |

: Tabla 12. Umbrales calibrados en validación.

La app usa automáticamente la variante con **mayor J en validación**, que es DINOv2 + kNN. La elección no mira la prueba.

![Figura 3. Calibración del umbral de DINOv2 + kNN en validación. Izquierda: distribución de la confianza de productos bien clasificados (verde) y de objetos ajenos (rojo). Derecha: tasas en función del umbral.](../results/umbral_embeddings_knn.png){width=92%}

La Figura 3 muestra la idea del rechazo:

- Los productos propios se concentran entre 0,65 y 0,95 de similitud.
- Los objetos ajenos cotidianos quedan por debajo de 0,45.
- Solo una cola de negativos difíciles invade la zona de los productos.

El umbral de MobileNetV3 queda en 0,985, muy cerca de 1, porque la red asigna probabilidades altísimas incluso a objetos que nunca vio. Es la sobreconfianza del softmax.

También se probó un **umbral distinto para cada producto**, calibrado con las fotos de validación predichas como ese producto. Mejora J en validación (0,974 frente a 0,940) pero casi no en prueba (0,968 frente a 0,966): se sobreajusta a los pocos negativos de validación. Se mantuvo el umbral global, que es más simple y generaliza igual.

### 5.5 Optimización para el despliegue

Ambos modelos se exportaron a **ONNX** (opset 18, lote dinámico) y se verificó que la salida coincida con PyTorch: diferencia máxima de puntaje de 2,7 × 10⁻⁶ en DINOv2 y misma predicción en el 100 % de validación.

Después se probó la **cuantización dinámica INT8 por canal**. Se adopta automáticamente solo si cumple dos condiciones: mantiene la decisión final (producto o rechazo) en al menos el 99 % de validación y además es más rápida.

| Variante | Latencia mediana (CPU) | Tamaño | Acuerdo de INT8 con FP32 (val.) | Decisión |
|---|---:|---:|---:|---|
| DINOv2, PyTorch | 16,2 ms | — | — | — |
| **DINOv2, ONNX FP32** | **13,0 ms** | **87,7 MB** | — | **Usada por la app** |
| DINOv2, ONNX INT8 | 13,4 ms | 22,5 MB | 98,3 % | Descartada: no es más rápida y cambia el 1,7 % de las decisiones |
| MobileNetV3, PyTorch | 64,9 ms | — | — | — |
| MobileNetV3, ONNX FP32 | 3,6 ms | 17,1 MB | — | Usada en la comparación |
| MobileNetV3, ONNX INT8 | 10,5 ms | 4,4 MB | 20,6 % | Descartada: la cuantización destruye las decisiones |

: Tabla 13. Latencia y tamaño de las variantes exportadas (CPU de una Mac con Apple M5 Pro, una foto por vez).

ONNX Runtime acelera DINOv2 un 20 % frente a PyTorch y MobileNetV3 18 veces. INT8 reduce el tamaño a la cuarta parte, pero en esta CPU no acelera. En MobileNetV3 cambia casi todas las decisiones, porque las activaciones *hard-swish* y los bloques *squeeze-and-excitation* son sensibles al error de cuantización dinámica. La verificación automática evitó desplegar un modelo dañado. INT8 sigue disponible para equipos con poca memoria.

## 6. Desarrollo de la aplicación (C6)

### 6.1 Arquitectura cliente–modelo–base de datos

![Figura 4. Arquitectura de la aplicación: cliente web en el celular, servidor FastAPI con ONNX Runtime, galería de embeddings y base de fichas JSON.](figuras/arquitectura.png){width=100%}

- **Cliente:** una página web adaptable al celular, hecha con HTML, CSS y JavaScript y sin dependencias.
  - Usa la cámara trasera en vivo con `getUserMedia` y dibuja el recuadro guía.
  - Si el navegador no permite la cámara en vivo, porque no hay HTTPS, abre la cámara nativa del sistema con `<input capture>`.
  - También permite subir una imagen.
  - La foto se reduce a 1024 px antes de enviarla.
- **Servidor:** FastAPI con dos rutas.
  - `GET /api/info` devuelve el entorno, los productos y el umbral.
  - `POST /api/reconocer` recibe la imagen y devuelve el producto, la ficha, la confianza, el umbral, el top-3 y las latencias.
- **Modelo:** ONNX Runtime en CPU. El servidor no necesita PyTorch.
- **Base de fichas:** JSON. Por debajo del umbral, el servidor **no envía ninguna ficha**, así que la interfaz no puede mostrar la de otro producto.

### 6.2 Flujo y cumplimiento de requisitos

![Figura 5. Flujo real de la app en un celular (capturas a 390 × 844 px, fotos de la sesión de prueba y un objeto ajeno): (a) cámara con recuadro guía; (b) objeto reconocido con su confianza y su ficha completa; (c) objeto ajeno, con «Producto no reconocido» y un consejo para volver a intentar; (d) el botón «Escanear otro producto» vuelve a la cámara.](figuras/app_flujo.png){width=100%}

| Requisito | Implementación |
|---|---|
| R1 Productos | 5 objetos de un mismo entorno, el hogar (Tabla 3) |
| R2 Captura | Cámara en vivo o cámara nativa del sistema; subir imagen como alternativa |
| R3 Reconocimiento | DINOv2 ViT-S/14 + similitud coseno kNN, exportado a ONNX; línea base MobileNetV3 |
| R4 Ficha | 4 campos por producto desde `fichas/productos.json`, validados con un esquema JSON |
| R5 Confianza | Porcentaje y barra con la marca del umbral; por debajo, aviso «Producto no reconocido», sin ficha y con consejo para la nueva foto |
| R6 Retorno | Botón «Escanear otro producto», también con Esc o la barra espaciadora: limpia el resultado y vuelve a la cámara |
| R7 Dataset propio | 648 fotos propias en 3 sesiones; prueba separada por sesión |

: Tabla 14. Requisitos mínimos y su implementación.

**Usabilidad y accesibilidad**, pensadas para el usuario del problema:

- texto grande y alto contraste;
- botón **«Escuchar»**, que lee el nombre y la ficha con la síntesis de voz del navegador (sin internet), y opción de lectura automática de cada resultado;
- vibración breve al reconocer y doble vibración al rechazar;
- región `aria-live` para lectores de pantalla y atajos de teclado;
- recuadro guía que coincide con el recorte del modelo;
- lista de los objetos reconocibles (botón «?»);
- detalle técnico plegable con el top-3 y los tiempos.

La «confianza» que se muestra es la similitud coseno promedio con los tres vecinos más parecidos, expresada en porcentaje. No es una probabilidad: por eso la barra muestra también el umbral, que es la referencia que importa.

### 6.3 Organización del código y ejecución

El repositorio tiene esta estructura (detalles en el `README.md`):

```
run.py                 # entrada única: pipeline (todo y sus pasos), app y presentar
presentar.command      # demostración en un solo paso (presentar.bat en Windows)
config.yaml            # rutas, semilla, hiperparámetros y umbrales
src/                   # pipeline: datos, modelos, umbral, exportación y evaluación
app/servidor.py        # FastAPI (API + archivos estáticos, HTTPS opcional)
app/static/            # interfaz: index.html, estilos.css, app.js
fichas/                # productos.json + esquema.json
models/                # galería, meta.json y modelos ONNX entrenados
results/               # métricas, tablas y figuras generadas
scripts/               # objetos ajenos, diagramas, capturas y documentos
docs/                  # protocolo, informes, guion y guía de defensa
```

`python run.py app --https` levanta la app con un certificado autofirmado. Desde el celular, conectado a la misma red Wi-Fi, se abre `https://<IP-de-la-computadora>:8000`, que permite la cámara en vivo. Para la demostración, `presentar.command` hace todo en un solo paso: prueba el modelo, levanta el servidor HTTPS y muestra un código QR para abrir la app desde el celular.

## 7. Evaluación experimental (C7)

### 7.1 Protocolo

Todas las métricas de esta sección se calculan sobre el conjunto de prueba:

- la **sesión 3** (170 fotos), que no se usó ni para construir la galería ni para elegir el umbral, ni para elegir el modelo;
- la mitad de prueba de los objetos ajenos (108 fotos).

La evaluación usa **la misma clase `Reconocedor` y el mismo archivo ONNX que la app**, así que los números reflejan lo que ve el usuario. Los intervalos de confianza del 95 % son de Wilson.

### 7.2 Resultados principales y comparación con la línea base

| Modelo | Exactitud sin umbral | F1 macro sin umbral | Exactitud del sistema (conocidos) | F1 macro del sistema | Rechazo de ajenos | AUROC | Falso rechazo | Latencia (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DINOv2 + kNN (app)** | **100 %** | **1,000** | **98,8 %** | **0,971** | **94,4 %** | **0,985** | **1,2 %** | 13 ms |
| DINOv2 + prototipo | 100 % | 1,000 | 95,3 % | 0,949 | 93,5 % | 0,984 | 4,7 % | 13 ms |
| MobileNetV3 *fine-tuning* | 92,9 % | 0,928 | 84,1 % | 0,840 | 84,3 % | 0,927 | 15,3 % | 4 ms |

: Tabla 15. Resultados en prueba (170 fotos de productos y 108 objetos ajenos).

El modelo de la app clasifica sin errores las 170 fotos de prueba sin umbral: exactitud 100 %, IC 95 % [97,8 %; 100 %]. Con el umbral acepta 168 y rechaza 2, con exactitud del sistema de 98,8 % [95,8 %; 99,7 %]. Además, **no aceptó ninguna foto de un producto con el nombre de otro producto**: su tasa de error aceptado es 0 %. Sobre las 278 fotos de prueba, incluidos los objetos ajenos, la decisión es correcta en el 97,1 %.

La línea base MobileNetV3 queda 7,1 puntos abajo sin umbral y 14,7 puntos abajo con umbral. Para rechazar objetos ajenos su umbral tiene que ser tan alto (0,985) que rechaza el 15,3 % de los productos válidos.

### 7.3 Matriz de confusión y métricas por producto

![Figura 6. Matriz de confusión del sistema (DINOv2 + kNN, con umbral) en prueba. La fila «(desconocido)» son los objetos ajenos; la columna «no reconocido» son los rechazos.](../results/confusion_dinov2_knn.png){width=72%}

| Producto | Precisión | *Recall* | F1 | Fotos |
|---|---:|---:|---:|---:|
| AirPods Max | 92,6 % | 92,6 % | 0,926 | 27 |
| Cereal | 97,9 % | 100 % | 0,989 | 47 |
| Llave | 100 % | 100 % | 1,000 | 30 |
| Taza | 100 % | 100 % | 1,000 | 40 |
| Zapatilla | 89,7 % | 100 % | 0,945 | 26 |

: Tabla 16. Métricas por producto del sistema (con umbral; los objetos ajenos aceptados cuentan como falsos positivos).

Los errores se reparten así:

- **Recall:** los 2 rechazos son de AirPods (fotos muy cercanas).
- **Precisión:** baja solo por objetos ajenos de la misma categoría: 2 auriculares tomados como AirPods, 1 caja tomada como Zucaritas y 3 zapatillas tomadas como la On.
- **Entre productos:** no hay ninguna confusión, consistente con la baja similitud entre prototipos (sección 3.1).

La línea base, en cambio, confunde 12 de las 40 tazas con los auriculares: sin umbral su *recall* en Taza es de solo 70 %, y con umbral cae a 42,5 %.

### 7.4 Rechazo de objetos desconocidos

| Modelo | Cotidianos (n = 69) | Negativos difíciles (n = 39) | Total (n = 108) | Fondo sin producto (n = 680) |
|---|---:|---:|---:|---:|
| **DINOv2 + kNN** | **100 %** | **84,6 %** | **94,4 %** [88,4; 97,4] | **99,6 %** |
| DINOv2 + prototipo | 100 % | 82,1 % | 93,5 % | — |
| MobileNetV3 *fine-tuning* | 84,1 % | 84,6 % | 84,3 % | 96,2 % |

: Tabla 17. Tasa de rechazo de objetos que no son ninguno de los cinco (prueba).

Para la última columna se recortaron las 4 esquinas de cada foto de prueba: la mesa o la pared, sin el producto. Simulan al usuario apuntando a una zona vacía.

![Figura 7. Confianza en prueba del modelo de la app: productos bien clasificados (verde) y objetos ajenos (rojo), con el umbral fijado en validación.](../results/confianza_prueba_dinov2_knn.png){width=92%}

El sistema rechaza **todos** los objetos cotidianos y el 99,6 % de los recortes de fondo. Los únicos 6 objetos ajenos aceptados son negativos difíciles de la misma categoría que un producto (Figura 9). Un modelo de propósito general los describiría como «auriculares» o «zapatilla», igual que al producto. La línea base rechaza peor los objetos cotidianos (84,1 %): su softmax sobreconfiado asigna más de 0,985 a 11 de ellos.

### 7.5 Latencia

- **Modelo:** 13,0 ms de mediana por foto en CPU con ONNX FP32 (p95 13,7 ms). Es 15 veces menos que la meta de 200 ms.
- **Respuesta completa** (envío, decodificación, modelo, ficha y respuesta): entre 19 y 29 ms en las capturas de la Figura 5, medidos por el propio navegador.

Desde un celular por Wi-Fi se suma el tiempo de subir una foto de unos 150 KB, que en una red doméstica es del orden de decenas a pocos cientos de milisegundos. Sigue muy por debajo de la meta de 2 s. La app muestra en pantalla, en cada consulta, el tiempo total medido en el celular (detalle técnico), así que la latencia en el dispositivo se puede verificar durante la demostración.

### 7.6 Robustez ante condiciones reales y degradadas

**Condiciones reales.** La galería se fotografió de día sobre madera, y la validación y la prueba de noche, con luz artificial, sobre granito negro reflectante y sobre una mesa blanca. Aun así:

- en la sesión 2 (granito reflectante, el fondo más difícil) se aceptan bien el 94,0 % de los productos;
- en la sesión 3 (mesa blanca), el 98,8 %.

**Condiciones degradadas.** Además se aplicaron siete perturbaciones sintéticas a las 170 fotos de prueba:

| Condición | DINOv2 + kNN: ficha correcta | DINOv2 + kNN: ficha equivocada | MobileNetV3: ficha correcta | MobileNetV3: ficha equivocada |
|---|---:|---:|---:|---:|
| Original | 98,8 % | 0 % | 84,1 % | 0,6 % |
| Poca luz (brillo × 0,35) | 96,5 % | 0 % | 78,8 % | 0 % |
| Sobreexposición (brillo × 1,8) | 99,4 % | 0 % | 74,1 % | 0,6 % |
| Desenfoque gaussiano | 87,1 % | 0 % | 70,0 % | 0 % |
| Oclusión del 25 % (cuadrado gris) | 18,8 % | 0 % | 46,5 % | 2,4 % |
| Rotación de 30° | 94,7 % | 0 % | 84,7 % | 0 % |
| Ruido gaussiano (σ = 25) | 83,5 % | 0 % | 25,9 % | 0 % |
| Baja resolución (64 px) | 58,8 % | 0 % | 61,2 % | 0 % |

: Tabla 18. Robustez ante perturbaciones (prueba). El resto hasta 100 % son rechazos.

![Figura 8. Fotos de prueba reconocidas correctamente (con umbral) bajo cada perturbación.](../results/robustez.png){width=85%}

El resultado más importante es la segunda columna: **en ninguna condición el modelo de la app mostró la ficha de otro producto**. Cuando la foto se degrada, la similitud baja y el sistema responde «no reconocido», que es el comportamiento seguro para el usuario: pide otra foto en lugar de equivocarse.

- Con poca luz, sobreexposición y rotación casi no pierde exactitud.
- La oclusión del 25 % es su punto débil, porque el cuadrado tapa justo el centro del objeto y la similitud con la galería cae bajo el umbral.
- MobileNetV3 «aguanta» más la oclusión, pero a costa de mostrar fichas equivocadas (2,4 %), y se derrumba con ruido (25,9 %).

### 7.7 Análisis de errores

![Figura 9. Todos los errores del modelo de la app en prueba: 2 rechazos de productos propios y 6 objetos ajenos aceptados.](../results/errores_dinov2_knn.png){width=95%}

Los errores responden a tres causas:

1. **AirPods rechazados** (IMG_3829 e IMG_3831, confianza 0,62 y 0,61 contra un umbral de 0,625). Son fotos muy cercanas, desde arriba, donde las copas metálicas ocupan casi todo el cuadro y reflejan la mesa. La galería tiene pocas vistas así de cerca. Quedaron a 0,01 del umbral; la solución es sumar a la galería 5 a 10 fotos cercanas, sin reentrenar.
2. **Auriculares ajenos aceptados como AirPods** (0,69 y 0,76). Comparten la forma de vincha con dos copas. DINOv2 los ve como «el mismo tipo de objeto», y el color oscuro del segundo se parece a la vincha de los AirPods.
3. **Zapatillas y caja de cereal ajenas aceptadas** (0,66 a 0,75). Zapatillas de cordones vistas de costado y una caja de cereal con colores saturados y personaje.

Estas confusiones del grupo 2 y 3 son difíciles incluso para una persona con baja visión. Para el usuario el costo es mostrar la ficha del objeto parecido. Por eso la ficha incluye una **descripción** con rasgos distintivos («gris plateado», «suela blanca», «caja azul») que permite confirmar el resultado.

La línea base tiene 44 errores en la misma prueba (`results/errores_mobilenetv3_fine-tuning.png`): 26 productos rechazados, 1 producto con la ficha de otro y 17 objetos ajenos aceptados. La mitad de sus errores son tazas de la mesa blanca: rechaza 22 y confunde 1 con los auriculares (sin umbral, 12 de las 40 tazas ya eran «auriculares»). Es coherente con el sobreajuste a la sesión 1 que muestran sus curvas: la red se apoya en el contexto de las fotos de entrenamiento más que en el objeto.

### 7.8 Experimentos adicionales

**Curva de aprendizaje (Figura 10).** Se repitió la evaluación con galerías de 1 a 40 fotos por producto, en 10 sorteos aleatorios por tamaño:

- **Con una sola foto por producto**, DINOv2 ya clasifica el 99,3 % sin umbral.
- Lo que mejora con más fotos es el **rechazo**: pasa de 85,6 % con 1 foto a 94,3 % con 40, y el AUROC de 0,957 a 0,985. Con más vistas en la galería, los productos propios encuentran vecinos más parecidos y se separan mejor de los ajenos.

Para el usuario esto significa que se puede **agregar un objeto nuevo con unas 10 a 20 fotos**, tomadas en un minuto, sin reentrenar.

![Figura 10. Curva de aprendizaje: exactitud sin umbral, exactitud del sistema y rechazo de objetos ajenos según la cantidad de fotos de galería por producto (media ± desvío de 10 sorteos).](../results/experimentos/curva_aprendizaje.png){width=100%}

**Mapa t-SNE (Figura 11).** La proyección t-SNE (van der Maaten & Hinton, 2008) de los embeddings de prueba muestra cinco grupos compactos y separados, uno por producto. Los objetos ajenos cotidianos quedan dispersos entre ellos, y los negativos difíciles aparecen junto al grupo del producto de su categoría (auriculares cerca de los AirPods, zapatillas cerca de la zapatilla). Es la misma estructura que explica los errores de la sección 7.7.

![Figura 11. t-SNE de los embeddings DINOv2 de la sesión de prueba (productos) y de los objetos ajenos de prueba.](../results/experimentos/tsne_dinov2.png){width=78%}

## 8. Discusión y conclusiones (C8)

| Objetivo | Meta | Resultado en prueba | ¿Cumple? |
|---|---|---|---|
| OE1 Dataset | ≥ 30 fotos por producto, 3 sesiones, sin fuga | 120 a 152 fotos por producto (648 en total), 3 sesiones con distinto fondo, luz y fecha; 0 duplicados entre conjuntos | Sí |
| OE2 Reconocimiento | Exactitud ≥ 90 %, F1 macro ≥ 0,90 | Exactitud 100 % y F1 macro 1,00 sin umbral; 98,8 % y 0,97 con umbral | Sí |
| OE3 Rechazo | ≥ 80 % de rechazo, ≤ 10 % de falso rechazo | 94,4 % de rechazo (100 % de cotidianos, 84,6 % de negativos difíciles); 1,2 % de falso rechazo | Sí |
| OE4 Latencia | Modelo < 200 ms en CPU; total < 2 s | 13 ms de modelo; 19–29 ms de respuesta total en red local | Sí |
| OE5 Comparación | Línea base y alternativas | +7,1 puntos de exactitud y +10,1 de rechazo frente a MobileNetV3 *fine-tuning*; mejor J que 4 alternativas congeladas | Sí |
| OE6 Fichas equivocadas | ≤ 5 % bajo condiciones degradadas | 0 % en las 7 perturbaciones (con oclusión, el 81 % se rechaza) | Sí |

: Tabla 19. Cumplimiento de los objetivos.

El trabajo llega a cinco conclusiones:

1. Para reconocer un inventario pequeño de objetos personales, **un modelo autosupervisado congelado más una galería de fotos supera a ajustar una CNN**, y además permite agregar objetos sin reentrenar.
2. El problema real no es distinguir los cinco objetos entre sí, que todos los modelos resuelven, sino **no confundirlos con objetos parecidos de la misma categoría**. Ahí DINOv2 rechaza mejor que los extractores supervisados.
3. **Calibrar el umbral con datos** (validación con objetos ajenos y criterio J) da un sistema que prefiere decir «no reconocido» antes que mostrar una ficha equivocada. Ese es el comportamiento adecuado para un usuario que no puede verificar visualmente la respuesta.
4. **Verificar la exportación** fue necesario: la cuantización INT8 habría cambiado casi todas las decisiones de MobileNetV3 sin que nada fallara visiblemente.
5. La **división por sesiones** fue clave para medir honestamente. La línea base llega a 99 % en entrenamiento pero a 93 % en una sesión nueva.

**Limitaciones:**

- **Un solo dispositivo y un solo hogar:** todas las fotos son de un iPhone 14 Pro. No se midió el rendimiento con otras cámaras o en otras casas.
- **Validación y prueba en la misma noche:** las sesiones 2 y 3 se tomaron con minutos de diferencia, con la misma luz y distinta superficie. El umbral se calibró en condiciones parecidas a las de la prueba, así que la tasa de aceptación en condiciones nuevas podría ser algo menor; en la sesión 2 fue de 94,0 %.
- **Objetos ajenos de internet:** los desconocidos son fotos de Caltech-256, muchas con fondo blanco y encuadre de catálogo, no fotos del mismo hogar. La tasa de rechazo de objetos ajenos reales de la casa todavía no se midió.
- **Negativos de la misma categoría:** la mitad de los auriculares y zapatillas ajenos de validación y prueba superan el umbral. Con 39 negativos difíciles en prueba, el intervalo de confianza es amplio.
- **Oclusión:** si se tapa el centro del objeto, el sistema casi siempre pide otra foto.
- **Infraestructura:** la app necesita una computadora encendida en la misma red. Para usar la cámara en vivo desde el celular hace falta HTTPS (certificado autofirmado).

**Trabajo futuro:**

1. Sumar 30 a 50 fotos propias de objetos ajenos de la casa (otras tazas, otros auriculares, otro calzado) para recalibrar el umbral y medir el rechazo en condiciones reales.
2. Ejecutar el modelo en el propio celular con ONNX Runtime Web (WebGPU o WASM), para funcionar sin servidor. El modelo INT8 de 22 MB es candidato.
3. Agregar objetos desde la app, tomando 10 a 20 fotos que se suman a la galería, sin reentrenar.
4. Usar consultas con varias fotos (o un video corto) promediando embeddings, para reducir los rechazos por oclusión.
5. Evaluar con usuarios con baja visión: tiempo para identificar un objeto con y sin la app, y satisfacción con la lectura en voz alta.

## 9. Reproducibilidad, ética y licencias (C9)

**Reproducibilidad.** El repositorio incluye:

- un README con la instalación y los pasos;
- `requirements.txt` (pipeline completo) y `requirements-app.txt` (solo la app, sin PyTorch), con versiones mínimas;
- `config.yaml` con todos los hiperparámetros y la semilla (42);
- la división exacta en `data/splits.csv`;
- los modelos entrenados en `models/`: galería, metadatos, pesos de PyTorch y ONNX.

Las 648 fotos propias (1,3 GB) no están en el repositorio, por su tamaño y porque muestran el interior de la casa del autor; están disponibles a pedido. Para usar la app no hacen falta: alcanza con los modelos de `models/`.

Un único comando, `python run.py todo`, regenera la división, los modelos, la exportación, las métricas, las figuras y los experimentos. Tarda unos 4,5 minutos en una Mac con Apple M5 Pro; el código usa CUDA o CPU si no hay MPS. Las cifras de este informe salen de `results/resumen.md` y `results/experimentos/experimentos.md`, generados por ese comando.

**Privacidad.**

- Las fotos propias muestran solo objetos, sobre mesas y mesadas, sin personas.
- De Caltech-256 se excluyeron las 5 imágenes con personas identificables.
- La app procesa cada foto en memoria y no la guarda. Todo corre en la red local, sin servicios externos.
- La lectura en voz alta usa la síntesis del propio navegador.

**Licencias.**

| Componente | Licencia |
|---|---|
| DINOv2 (código y pesos) | Apache 2.0 |
| timm y PyTorch | Apache 2.0 y BSD-3 |
| ONNX Runtime y FastAPI | MIT |
| Caltech-256 | CC BY 4.0, citado según pide la licencia |
| Pesos ImageNet de MobileNetV3, ViT-S/16 y ResNet-50 (timm) | Apache 2.0, uso académico de los datos de preentrenamiento |
| Marcas mencionadas (Apple, Kellogg's, On) | Solo identifican los objetos del usuario |

: Tabla 20. Licencias de los componentes.

## Referencias

Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). Emerging properties in self-supervised vision transformers. En *Proceedings of the IEEE/CVF International Conference on Computer Vision* (pp. 9650–9660).

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. En *International Conference on Learning Representations*.

Geng, C., Huang, S.-J., & Chen, S. (2021). Recent advances in open set recognition: A survey. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 43*(10), 3614–3631. https://doi.org/10.1109/TPAMI.2020.2981604

Google. (s. f.-a). *Google Lens*. https://lens.google/

Google. (s. f.-b). *Lookout: Assisted vision*. https://play.google.com/store/apps/details?id=com.google.android.apps.accessibility.reveal

Griffin, G., Holub, A., & Perona, P. (2007). *Caltech-256 object category dataset* (Technical Report 7694). California Institute of Technology. https://doi.org/10.22002/D1.20087

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. En *Proceedings of the 34th International Conference on Machine Learning* (pp. 1321–1330).

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778).

Hendrycks, D., & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. En *International Conference on Learning Representations*.

Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. En *Proceedings of the IEEE/CVF International Conference on Computer Vision* (pp. 1314–1324).

Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 2704–2713).

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324.

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *International Conference on Learning Representations*.

Microsoft. (s. f.). *Seeing AI*. https://www.seeingai.com/

ONNX Runtime developers. (2021). *ONNX Runtime* [Software]. https://onnxruntime.ai/

Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., et al. (2024). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research*.

Peng, J., Xiao, C., & Li, Y. (2020). RP2K: A large-scale retail product dataset for fine-grained image classification. *arXiv:2006.12634*.

Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. En *Proceedings of the 38th International Conference on Machine Learning* (pp. 8748–8763).

Snell, J., Swersky, K., & Zemel, R. (2017). Prototypical networks for few-shot learning. En *Advances in Neural Information Processing Systems 30*.

Steiner, A., Kolesnikov, A., Zhai, X., Wightman, R., Uszkoreit, J., & Beyer, L. (2022). How to train your ViT? Data, augmentation, and regularization in vision transformers. *Transactions on Machine Learning Research*.

van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research, 9*, 2579–2605.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. En *Advances in Neural Information Processing Systems 30*.

Wei, Y., Tran, S., Xu, S., Kang, B., & Springer, M. (2020). Deep learning for retail product recognition: Challenges and techniques. *Computational Intelligence and Neuroscience, 2020*, 8875910.

Wightman, R. (2019). *PyTorch image models* [Software]. GitHub. https://github.com/huggingface/pytorch-image-models

Wightman, R., Touvron, H., & Jégou, H. (2021). ResNet strikes back: An improved training procedure in timm. *arXiv:2110.00476*.

World Health Organization. (2019). *World report on vision*. https://www.who.int/publications/i/item/9789241516570

Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? En *Advances in Neural Information Processing Systems 27*.

Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer, 3*(1), 32–35.
