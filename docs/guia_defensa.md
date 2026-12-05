# Guía para la defensa (P6: 2 preguntas × 4 pts, unos 2 minutos cada una)

El banco oficial de 10 preguntas no está en la rúbrica: **pedíselo al docente**. Mientras tanto, estas son las preguntas más probables, con la respuesta apoyada en datos del propio proyecto, que es lo que pide el nivel 4/4. Las notas del orador de cada diapositiva tienen los datos técnicos, y las figuras de apoyo están en `results/`.

Estructura sugerida para cada respuesta: **concepto en una frase → qué hicimos → número que lo respalda → limitación o alternativa**.

---

**1. ¿Por qué eligieron DINOv2 + kNN y no otro modelo?**
Porque el problema es reconocer *estos* cinco objetos y rechazar todo lo demás, incluidos objetos muy parecidos. DINOv2 se preentrenó de forma autosupervisada con 142 M de imágenes y aprendió a dar la misma «huella» a distintas vistas de un mismo objeto. Se comparó con cinco alternativas (informe técnico, sección 5.1): todas identifican el 100 % de los propios, pero DINOv2 + kNN es la que más ajenos rechaza (94,4 % frente a 83,3–88,9 %) y la de mejor J en prueba (96,6 %). Contra la línea base MobileNetV3 reentrenada: 98,8 % frente a 84,1 % de exactitud del sistema y 94,4 % frente a 84,3 % de rechazo. Además, sumar un objeto no requiere reentrenar.

**2. ¿Qué es el transfer learning y cómo lo usaron?**
Es reutilizar lo que una red aprendió en una tarea grande para otra tarea con pocos datos. Se usó de dos formas: (a) DINOv2 como **extractor congelado**: no se toca ningún peso, solo se calculan embeddings; (b) MobileNetV3 con **fine-tuning**: se reemplazó la cabeza por una de 5 salidas, se entrenaron 4 épocas solo la cabeza y luego toda la red, 20 épocas en total, con aumento de datos.

**3. ¿Cómo eligieron el umbral de confianza?**
Con el conjunto de **validación** (sesión 2 + 118 ajenos), nunca con la prueba. Se barrió τ y se eligió el que maximiza J = (propios aceptados y correctos + ajenos rechazados) / 2, una variante del índice de Youden. Resultado: τ = 0,625. La figura `results/umbral_embeddings_knn.png` muestra que separa las dos distribuciones; la diapositiva 5 lo explica con dos ejemplos. En prueba dio 1,2 % de falso rechazo y 94,4 % de rechazo de ajenos.

**4. ¿Cómo evitaron la fuga de datos?**
La división es **por sesión completa**: la sesión 1 es la galería o entrenamiento, la 2 es validación y la 3 es prueba. Las sesiones cambian superficie, fondo y luz, y la galería es de tres semanas antes. Además se controlaron duplicados por hash MD5: 0 repetidos entre conjuntos. Una división al azar habría puesto fotos casi idénticas, de la misma ráfaga, en entrenamiento y prueba, e inflado los resultados.

**5. ¿Qué es la similitud coseno y por qué normalizan los vectores?**
Es el coseno del ángulo entre dos vectores: mide si «apuntan» en la misma dirección, sin importar la magnitud. Con vectores de norma 1 se reduce a un producto punto, que es rápido, y queda acotada en [−1, 1], lo que permite comparar contra un umbral fijo. La confianza de la app es el promedio de la similitud con los 3 vecinos más parecidos de la galería.

**6. ¿Qué diferencia hay entre una CNN y un ViT?**
La CNN (MobileNetV3, ResNet) aplica filtros locales con pesos compartidos y amplía el campo receptivo capa a capa. El ViT (DINOv2) divide la imagen en parches de 14 × 14, los convierte en vectores y usa autoatención, softmax(QKᵀ/√d)·V, que relaciona todos los parches entre sí desde la primera capa. Tiene menos sesgo inductivo, por eso necesita preentrenarse con muchos datos.

**7. ¿Qué son la softmax y la entropía cruzada?**
La softmax convierte los logits en probabilidades que suman 1. La entropía cruzada, −log p de la clase verdadera, penaliza mucho estar seguro de la clase equivocada. Es la pérdida con la que se entrenó MobileNetV3. Detalle importante: la softmax **obliga** a repartir la probabilidad entre las 5 clases, por eso rechaza peor los objetos ajenos. Con DINOv2, la regresión logística rechazó el 88,0 % y el kNN el 94,4 %.

**8. ¿Por qué F1 macro y no solo exactitud?**
F1 combina precisión y recall, y el promedio macro pesa igual a cada producto, aunque tengan distinta cantidad de fotos (26 a 47 en prueba). Así se ve si una clase falla. Por ejemplo, con umbral, AirPods tiene recall de 92,6 % (2 rechazos) y la zapatilla precisión de 89,7 % (3 ajenos aceptados), aunque la exactitud global sea de 98,8 %. F1 macro del sistema: 0,971.

**9. ¿Cómo interpretan la matriz de confusión?**
Las filas son el objeto real y las columnas la respuesta de la app. La diagonal son aciertos; la columna «No rec.» son rechazos y la fila «Ajeno» son objetos que no son ninguno de los cinco. Lo central es que fuera de la diagonal, entre productos propios, todo es cero: ninguna foto propia recibió la ficha de otro objeto. Los errores son 2 AirPods rechazados y 6 ajenos aceptados (2 auriculares, 1 caja de cereal y 3 zapatillas).

**10. ¿Qué hicieron para el despliegue?**
Se exportó a ONNX (opset 18) y se sirve con ONNX Runtime en CPU, sin PyTorch: 13,0 ms por foto frente a 16,2 en PyTorch. Se probó la cuantización dinámica INT8 con una regla automática: se adopta solo si mantiene ≥ 99 % de las decisiones en validación y además es más rápida. DINOv2 INT8 (22,5 MB) no fue más rápida y cambió el 1,7 % de las decisiones, así que se descartó; en MobileNetV3, INT8 cambió casi todas. La app usa el FP32 de 87,7 MB (informe técnico, sección 5.5, y `results/latencia.png`).

**11. ¿Por qué falla en tal caso? (análisis de errores)**
Diapositiva 7 y `results/errores_dinov2_knn.png`. (a) AirPods sacados muy de cerca, con confianza 0,62 frente a un umbral de 0,625: la galería no tenía esa vista. El costo es bajo, porque la app pide otra foto, y se mitiga sumando fotos cercanas a la galería. (b) Una zapatilla ajena aceptada como la On, con 0,75: es de la misma categoría, color y forma. Se mitiga con rasgos visibles al inicio de la ficha («suela blanca y logo blanco») y calibrando con objetos ajenos de la propia casa.

**12. ¿Cómo agregarían un sexto producto?**
Se sacan unas 10 a 20 fotos o más en `data/fotos/<Nuevo>/sesion1`, se corre `python run.py entrenar --solo embeddings`, que tarda segundos, y se agrega su ficha en `fichas/productos.json`. No hay que reentrenar la red. Conviene correr `python run.py evaluar` para verificar que el umbral sigue bien. La curva de aprendizaje muestra que con 3 fotos por objeto ya reconoce el 98,6 % (con umbral). Con MobileNetV3 habría que reentrenar todo.

**13. ¿Qué aumento de datos usaron y por qué no volteo horizontal?**
Solo para la línea base (DINOv2 no se entrena): recorte aleatorio con escala 0,4–1, rotación, perspectiva, ColorJitter y desenfoque. Simulan distancia, ángulo, luz y foco. No se usó volteo horizontal porque invierte textos y logos, como la caja de cereal o el logo On, que son rasgos distintivos.

**14. ¿Qué limitaciones tiene el sistema?**
Se probó en una casa, con un celular (iPhone 14 Pro) y cinco objetos. Los ajenos casi idénticos a veces se aceptan: 84,6 % de rechazo en los «mismo tipo». Las sesiones de validación y prueba tienen luz parecida, porque se tomaron la misma noche. Reconoce un objeto por foto, centrado, y necesita una computadora encendida en la misma red. Los ajenos de la evaluación son de Caltech-256, no de la casa.

**15. ¿Qué pasa con la privacidad?**
Las fotos se procesan en memoria en la computadora de la casa: no se guardan ni salen a internet. El dataset no tiene personas: de Caltech-256 se excluyeron 5 imágenes con personas identificables. Las fotos propias se publican solo si el autor quiere.

**16. ¿Qué es el AUROC y qué valor obtuvieron?**
Es la probabilidad de que un objeto propio elegido al azar tenga más confianza que un ajeno elegido al azar; mide la separación sin depender del umbral. DINOv2 + kNN: 0,985. MobileNetV3 reentrenada: 0,927. Ojo: MobileNetV3 congelada + kNN tiene un AUROC de 0,991, pero con el umbral elegido en validación rechaza menos (88,9 %), por eso se compara con J.

**17. ¿Cuál es el intervalo de confianza de sus resultados?**
IC 95 % de Wilson: exactitud del sistema 168/170 = 98,8 % [95,8; 99,7]; sin umbral 170/170 = 100 % [97,8; 100]; rechazo 102/108 = 94,4 % [88,4; 97,4]. Con 108 ajenos, el rechazo tiene un margen de unos ±4–5 puntos.
