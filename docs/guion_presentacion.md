# Guion de la presentación (máximo 15:00)

Diapositivas: `docs/entrega/presentacion.pptx` (copia en PDF: `presentacion.pdf`). Cada diapositiva tiene en las **notas del orador** lo que hay que decir y su tiempo.

> **Regla crítica:** si la exposición pasa de 15:00 se pierden los puntos de P2 a P5. La rúbrica no es del todo clara sobre si también se pierde P6, así que conviene preguntarlo al docente. El objetivo es terminar en **13:15**, con 1:45 de margen para imprevistos de la demo. Ensayar con cronómetro al menos dos veces. El reloj corre desde la primera diapositiva hasta el cierre.

## Tiempos por diapositiva

| Tiempo | Diapositiva | Criterio | Idea central (no leer la diapositiva) |
|---|---|---|---|
| 0:00–0:30 | 1. Portada | P2 | Qué es «¿Qué es esto?» en una frase; presentar a quien habla |
| 0:30–1:30 | 2. Problema | P2 | Usuario con baja visión o adulto mayor; 2200 M de personas (OMS); las apps actuales reconocen «una taza», no *tu* taza |
| 1:30–2:15 | 3. Objetivos | P2 | Seis objetivos con meta numérica; los clave son OE3 (rechazar ajenos) y OE6 (no mostrar fichas equivocadas) |
| 2:15–3:15 | 4. Productos y dataset | P3 | 5 objetos, 648 fotos, 3 sesiones; división por sesión para evitar fuga; 226 objetos ajenos de Caltech-256 |
| 3:15–4:30 | 5. Modelo | P3 | DINOv2 congelado, huella de 384 números, 3 vecinos más parecidos y umbral 0,625 elegido en validación |
| 4:30–5:15 | 6. Arquitectura | P3 | Celular → FastAPI + ONNX en la PC de la casa → ficha; R1–R7; voz y vibración |
| **5:15–9:00** | **7. Demo en vivo** | **P3** | Ver el guion de la demo abajo (3:45) |
| 9:00–9:50 | 8. Resultados | P4 | 100 % sin umbral, 98,8 % con ficha, 94,4 % de ajenos rechazados, 13 ms; unos 15 puntos más que MobileNetV3 |
| 9:50–10:40 | 9. Matriz de confusión | P4 | Ninguna foto propia recibió la ficha de otro objeto; errores: 2 rechazos y 6 ajenos de la misma categoría |
| 10:40–11:20 | 10. Robustez | P4 | 0 % de fichas equivocadas en 8 condiciones; ante la duda, rechaza y pide otra foto |
| 11:20–12:10 | 11. Errores | P4 | AirPods muy de cerca (rechazo barato) y zapatilla ajena (rasgos en la ficha y calibración en casa) |
| 12:10–12:40 | 12. Conclusiones | P4 | Los seis objetivos se cumplieron; la dificultad real son los objetos parecidos |
| 12:40–13:15 | 13. Limitaciones y próximos pasos | P4 | Una casa y un celular; piloto con usuarios y modelo en el celular; «¿Preguntas?» |
| — | 14–15. Anexo | P6 | **No se presentan**: sirven para responder «¿por qué DINOv2?» y «¿cómo lo desplegaron?» |

Todos los integrantes tienen que hablar (P5). Una distribución posible: A presenta las diapositivas 1 a 4, B la 5, la 6 y la demo, y C de la 8 a la 13. Si el trabajo es individual, ignorar esto.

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
- [ ] Tener a mano la guía de defensa (`docs/guia_defensa.md`) y las diapositivas del anexo.
