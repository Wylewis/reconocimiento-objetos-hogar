# Protocolo de captura de fotos

Esta guía explica **qué fotos sacar y dónde ponerlas**. Seguirla al pie de la letra asegura los puntos del criterio C4 (dataset) y evita la fuga de datos, que es lo que más penaliza la rúbrica.

---

## 1. Antes de sacar fotos: elegí el entorno y los 5 productos

- **Un solo entorno** (laboratorio, oficina, taller, farmacia, biblioteca…) y **5 objetos distintos** de ese entorno.
- **Incluí a propósito un par parecido** (dos objetos de forma o color similar). La rúbrica lo pide en C3 para "poner a prueba el modelo" y da material para el análisis de errores.
- Elegí objetos que puedas **llevar el día de la presentación**: la demo en vivo tiene que reconocer al menos 3 con objetos físicos o fotos nuevas.
- Evitá objetos transparentes o muy reflectantes (vidrio, metal pulido) salvo que quieras el desafío.

## 2. Dónde van las fotos

Ya están creadas estas carpetas:

```
data/fotos/
├── producto_1/            ← renombrá la carpeta con el id del producto (ej. multimetro)
│   ├── sesion1/           ← fotos de la sesión 1
│   ├── sesion2/
│   └── sesion3/
├── producto_2/ … producto_5/
└── _desconocidos/         ← objetos que NO son ninguno de los 5
    ├── sesion1/
    └── sesion2/
```

- **Nombres de carpeta**: en minúsculas, sin espacios ni tildes (`multimetro`, `pipeta_100ul`, `cable_hdmi`). Ese nombre es el `id` de la ficha en `fichas/productos.json`.
- Sirve cualquier formato: JPG, PNG, **HEIC del iPhone** y WEBP. **No hace falta recortar ni renombrar** las fotos.
- Si preferís no renombrar las carpetas, dejalas como están y pasame la lista de productos. Las renombro yo.

## 3. Qué es una "sesión" y por qué importa

Una sesión es **un momento distinto de captura**: otro día u hora, otra luz, otro fondo y, si se puede, otro celular. El código manda **la sesión 3 entera a prueba** y **la sesión 2 entera a validación**. Así el modelo se evalúa con fotos de un momento que nunca vio, que es lo que pide C4 ("división sin fuga, sesiones distintas").

| Sesión | Uso | Recomendación |
|---|---|---|
| `sesion1` | Entrenamiento | Condiciones "normales": buena luz, fondo habitual del entorno |
| `sesion2` | Validación (elige el umbral) | Otro día u hora, otro fondo u otra luz |
| `sesion3` | **Prueba final** (métricas del informe) | Lo más parecido a la demo: otro lugar, otra luz y, si se puede, otro celular |

> **Nunca copies la misma foto en dos sesiones.** `verificar` detecta duplicados exactos y frena el entrenamiento.

## 4. Cuántas fotos

| Qué | Por sesión | Total |
|---|---|---|
| Cada producto | **12 a 15** | 36 a 45 (la rúbrica pide ≥ 30) |
| `_desconocidos` | 12 a 15 (objetos distintos en cada sesión) | 25 a 30 |

Más fotos en `sesion1` (por ejemplo 20) suelen mejorar el modelo. Validación y prueba necesitan como mínimo 8 a 10 por producto.

## 5. Cómo variar las fotos dentro de cada sesión

Para cada producto, rotá por esta lista (≈ 2 fotos por fila):

- **Ángulo:** de frente, de costado, desde arriba, a 45°, de atrás.
- **Distancia:** cerca (el objeto ocupa casi todo el cuadro), media y lejos (ocupa ~30 %).
- **Posición del objeto:** parado, acostado, girado.
- **Luz:** natural, artificial, con algo de sombra.
- **Fondo:** mesa, estante, piso, sostenido con la mano (la mano tapando un poco el objeto está bien).

Además:

- **Centrá el objeto.** La app analiza el cuadrado central de la imagen (el recuadro blanco de la cámara).
- Foto vertical u horizontal, da igual.
- **Sin caras de personas** (privacidad, criterio C9). Si aparece alguien, recortalo o descartá la foto.
- **No uses fotos de internet**: la rúbrica las penaliza (C4 "insuficiente").

## 6. Desconocidos (no los saltees)

Son fotos de **objetos del mismo entorno que no son ninguno de los 5**, incluidos algunos parecidos. Sirven para:

1. calibrar el umbral que decide "producto no reconocido" (R5), y
2. medir la **tasa de rechazo de objetos fuera de los 5**, que pide C7.

Poné objetos **distintos** en `sesion1` y en `sesion2`: una carpeta se usa para calibrar y la otra para la prueba.

## 7. (Opcional, suma en C7) Condiciones difíciles

C7 pide "pruebas en condiciones reales (luz, ángulo, oclusión)". El código ya aplica perturbaciones sintéticas (oscurecer, desenfocar, tapar, rotar). Si además querés pruebas reales, sacá 3 a 5 fotos por producto en cada condición:

```
data/condiciones/
├── poca_luz/<id_producto>/…
├── oclusion/<id_producto>/…          ← tapado parcialmente con la mano u otro objeto
├── angulo_extremo/<id_producto>/…
└── fondo_desordenado/<id_producto>/…
```

## 8. Anotá el protocolo (va al informe, C4)

Completá esta tabla mientras sacás las fotos. Va casi textual al informe:

| Sesión | Fecha y hora | Lugar | Luz | Fondos | Dispositivo | Notas |
|---|---|---|---|---|---|---|
| sesion1 | | | | | | |
| sesion2 | | | | | | |
| sesion3 | | | | | | |
| desconocidos | | | | | | |

## 9. Pasar las fotos a la compu

- **iPhone → Mac:** AirDrop, o Fotos → Exportar. El HEIC sirve tal cual.
- **Android:** cable USB, Google Fotos o Drive.
- Arrastralas a la carpeta de su sesión. Cuando termines, avisame y corro todo:

```bash
.venv/bin/python run.py todo
```

## Checklist

- [ ] 5 carpetas de producto con nombre definitivo, cada una con `sesion1`, `sesion2` y `sesion3`
- [ ] ≥ 30 fotos por producto en total, ≥ 8 en cada sesión de validación y prueba
- [ ] Un par de productos parecidos
- [ ] `_desconocidos` con objetos distintos en `sesion1` y `sesion2`
- [ ] Ninguna foto repetida entre sesiones, ninguna cara, ninguna foto de internet
- [ ] Tabla de protocolo completada
