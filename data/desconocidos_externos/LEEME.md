# Objetos desconocidos externos (Caltech-256)

**Qué son:** 226 fotos de objetos que **no** son ninguno de los 5 productos. Vienen de 25 categorías de Caltech-256:
- **Negativos difíciles** (`dificil_*`): objetos de la misma clase que los productos, como otras tazas, jarros, teteras, zapatillas, auriculares, cajas de cereal, navajas y iPods.
- **Objetos cotidianos** (`cotidiano_*`): mouse, teclado, calculadora, lata, botella, cuchara, sartén, tostadora, medias, anteojos, reloj, linterna, lamparita, paraguas, peluche y CD.

**Para qué se usan:** solo para el umbral de rechazo, nunca para entrenar.
- Dentro de cada categoría, las fotos se alternan entre **validación**, que sirve para elegir el umbral, y **prueba**, que sirve para medir la tasa de rechazo.
- Cada foto muestra un objeto distinto, así que validación y prueba nunca comparten objetos.

**Por qué externos:** completan los desconocidos fotografiados por el equipo (`data/fotos/_desconocidos/`) con muchos negativos difíciles y variados, que serían difíciles de conseguir en una casa. Si hay desconocidos propios, el pipeline usa los dos conjuntos e informa la tasa de rechazo de cada uno por separado.

**Privacidad:** se revisaron todas a mano y se excluyeron 5 fotos con personas identificables (`EXCLUIR` en el script).

**Cómo regenerarlas:**

```bash
python scripts/desconocidos_externos.py
```

**Fuente y licencia:** Griffin, G., Holub, A., & Perona, P. (2007). *Caltech-256 Object Category Dataset* (Technical Report 7694). California Institute of Technology. Datos en CaltechDATA, https://doi.org/10.22002/D1.20087, con licencia CC BY 4.0. Copia usada: Hugging Face `ilee0022/Caltech-256`, split de prueba.
