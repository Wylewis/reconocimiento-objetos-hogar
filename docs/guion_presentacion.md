# Guion de la presentación (máximo 15:00)

Diapositivas: **10 diapositivas** en lenguaje simple, en `docs/entrega/presentacion.pptx` (y `presentacion.pdf`, por si la computadora del aula no tiene PowerPoint). Cada diapositiva tiene en las **notas del orador** su tiempo, qué decir y los datos técnicos para la defensa.

> **Regla crítica:** si la exposición pasa de 15:00 se pierden los puntos de P2 a P5. La rúbrica no es del todo clara sobre si también se pierde P6, así que conviene preguntarlo al docente. El objetivo es terminar en **12:00**, con 3:00 de margen para imprevistos de la demo, que ahora va al final. Ensayar con cronómetro al menos dos veces. El reloj corre desde la primera diapositiva hasta el cierre.

## Tiempos por diapositiva

| Tiempo | Diapositiva | Criterio | Idea central (no leer la diapositiva) |
|---|---|---|---|
| 0:00–0:30 | 1. Portada | P2 | Qué es «¿Qué es esto?» en una frase; presentar a quien habla |
| 0:30–1:30 | 2. El problema | P2 | Usuario con baja visión; 2200 millones de personas (OMS); las apps actuales reconocen «una taza», no *tu* taza; nuestra idea es el objetivo general. Anticipar: «nos pusimos 6 metas medibles, que vemos al final» |
| 1:30–2:30 | 3. Qué hace la app | P2–P3 | Los cuatro pasos: foto, comparación en la computadora de la casa, ficha en voz alta y «no reconocido»; requisitos R1–R7 |
| 2:30–3:30 | 4. Objetos y fotos | P3 | 5 objetos, 648 fotos en 3 sesiones (enseñar, ajustar, examen) para evitar fuga; 226 objetos ajenos de Caltech-256 |
| 3:30–4:45 | 5. Cómo reconoce | P3 | DINOv2 congelado, «huella» de 384 números, las 3 fotos más parecidas y mínimo de 62,5 % elegido con las fotos para ajustar |
| 4:45–5:45 | 6. Resultados del examen | P4 | 168 de 170 con la ficha correcta, 0 confusiones, 102 de 108 ajenos rechazados, 0,03 s; 15 puntos más que el método clásico (MobileNetV3) |
| 5:45–6:45 | 7. Errores y fotos difíciles | P4 | 2 rechazos de AirPods y 6 ajenos parecidos; con fotos malas, 0 fichas equivocadas: ante la duda pide otra foto |
| 6:45–7:30 | 8. Las 6 metas | P2–P4 | Los seis objetivos específicos, cada uno con su meta numérica y su resultado: todos cumplidos |
| 7:30–8:15 | 9. Límites y próximos pasos | P4 | Una casa y un celular, objetos casi iguales, necesita la computadora; piloto con usuarios y app dentro del celular |
| **8:15–12:00** | **10. Demo en vivo y preguntas** | **P3** | Ver el guion de la demo abajo (3:45); cerrar con «¿Preguntas?» |

Todos los integrantes tienen que hablar (P5). Una distribución posible: A presenta las diapositivas 1 a 4, B de la 5 a la 7, y C la 8, la 9 y la demo. Si el trabajo es individual, ignorar esto.

## Guion de la demo (nivel «Excelente» de P3)

La rúbrica pide al menos 3 de los 5 productos con fotos u objetos nuevos, la ficha, la confianza, un caso «no reconocido» y el retorno. **El paso a paso completo, con el comando, el ensayo y los planes B y C, está en [demo_en_vivo.md](demo_en_vivo.md).**

1. Mostrar la app abierta en el celular, con la pantalla proyectada (QuickTime y cable) o con la laptop como cámara.
2. **Cereal:** centrar en el recuadro y sacar la foto. Mostrar la ficha y la confianza frente a la marca del umbral, y tocar **«Escuchar»**.
3. **«Escanear otro producto»** → **zapatilla** → ficha; abrir «Detalle técnico» para mostrar los 13 ms.
4. **«Escanear otro producto»** → **taza**, con una foto sacada en ese momento → ficha.
5. **Objeto ajeno «seguro»** (botella, mouse o calculadora; no otros auriculares, zapatillas ni cereales) → **«Producto no reconocido»** con el consejo para la nueva foto → retorno.
6. Solo si sobra tiempo: la llave o los AirPods (funcionan, con menos margen sobre el umbral) o un objeto propio tapado a medias, que debería rechazar y pedir otra foto.

Se eligieron cereal, zapatilla y taza porque en la prueba son los de más margen sobre el umbral (confianza media 0,88, 0,84 y 0,78, frente a 0,625).

**Qué decir durante la demo:** «la confianza es la similitud con las fotos de referencia; la marca negra es el umbral elegido en validación», «si no supera el umbral, no muestra ninguna ficha para no equivocarse», y «cada foto tarda unos 13 ms en el modelo».

## Antes de la presentación

- [ ] Cargar el celular y la laptop. Probar la red del aula; si aísla a los dispositivos, compartir internet desde el iPhone, porque la app no usa internet, solo la red local.
- [ ] Levantar la app 10 minutos antes con **`./presentar.command`** (o `presentar.bat` en Windows): hace un autotest, muestra un QR para el celular y evita que la compu se suspenda. Aceptar el certificado en el celular.
- [ ] Ensayar la demo **en el aula**, con su iluminación. Si falla mucho, sumar unas fotos de esas condiciones a `data/fotos/<Producto>/sesion1` y correr `python run.py entrenar --solo embeddings` (requiere `requirements.txt`). Tarda segundos.
- [ ] Llevar un objeto ajeno «seguro», que se haya probado antes que la app rechaza.
- [ ] **Plan B**, si se cae la red o no hay cable: abrir la app en la laptop en `https://localhost:8000` y usar la cámara web.
- [ ] **Plan C:** «Subir imagen» con las fotos de `demo_respaldo/` o desde la galería del celular.
- [ ] **Nunca** reemplazar la demo por un video: queda como «En desarrollo» (50 %).
- [ ] Llevar impreso el informe ejecutivo (`docs/entrega/informe_ejecutivo.pdf`, 5 páginas).
- [ ] Tener a mano la guía de defensa (`docs/guia_defensa.md`); los datos técnicos de cada diapositiva están en sus notas del orador.
