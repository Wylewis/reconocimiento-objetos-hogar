# Demo en vivo: guía para el día de la presentación

La rúbrica (P3, nivel «Excelente») pide mostrar en vivo **al menos 3 de los 5 objetos** con fotos nuevas, la **ficha**, la **confianza**, un caso **«no reconocido»** y el **retorno** a la cámara. La demo ocupa la última diapositiva (la 10), de 8:15 a 12:00 (3:45), y después vienen las preguntas.

## El comando

En la Mac, en una terminal:

```bash
~/Downloads/Materias/ComputerVision/ProyectoFinal/presentar.command
```

También funciona con doble clic en `presentar.command` desde Finder. En Windows: doble clic en `presentar.bat`.

En alrededor de un segundo, el comando:

1. carga el modelo y hace un **autotest** (3 fotos de prueba de cada objeto y 3 objetos ajenos), así que si algo está roto lo ves antes de empezar;
2. levanta el servidor HTTPS; si el puerto 8000 está ocupado, usa el siguiente libre;
3. muestra un **QR** con la dirección para el celular y abre la app en el navegador de la compu;
4. evita que la compu se suspenda mientras la app está abierta.

La primera vez en una compu nueva crea el entorno e instala lo necesario (requiere internet y unos 2 minutos). Después funciona **sin internet**. Para cerrar la app: `Ctrl + C`.

## Qué llevar

- [ ] Los objetos de la demo: **cereal, zapatilla y taza**. La llave y los AirPods, opcionales.
- [ ] Un objeto ajeno «seguro»: **una botella de agua, un mouse o una calculadora**.
- [ ] La Mac y el iPhone cargados, y el **cable** del iPhone para proyectar su pantalla.

## Esta noche: ensayo de 15 minutos

1. Correr el comando.
2. Escanear el QR con la cámara del iPhone. Safari avisa «Esta conexión no es privada» porque el certificado es propio: **Mostrar detalles → visitar este sitio web → Visitar sitio web**. Después, **permitir la cámara**.
3. Hacer la demo completa de abajo una vez, con cronómetro.
4. En la compu, el navegador muestra el mismo aviso: en Chrome, **Configuración avanzada → Continuar**; en Safari, **Mostrar detalles → visitar este sitio web**.

## En el aula, 10 minutos antes

1. Conectar la Mac al Wi-Fi del aula y correr el comando.
2. Escanear el QR con el iPhone y sacar una foto de prueba.
3. **Si el celular no abre la página** (el Wi-Fi de muchas universidades aísla a los dispositivos entre sí): en el iPhone, activar **Compartir Internet**; conectar la Mac a esa red; cerrar la app con `Ctrl + C` y volver a correr el comando. Aparece un QR nuevo, con una dirección `172.20.10.x`.
4. **Proyectar el iPhone:** conectarlo a la Mac con el cable, abrir **QuickTime Player → Archivo → Nueva grabación de película**, tocar la flecha junto al botón rojo y elegir el iPhone como cámara. Ponerlo en pantalla completa.
5. En el iPhone: subir el brillo, sacar el modo silencio, subir el volumen (para la lectura en voz alta) y activar «No molestar».

## Guion de la demo (3:45)

| # | Qué hacer | Qué se ve | Qué decir |
|---|---|---|---|
| 1 | **Cereal:** centrarlo en el recuadro y sacar la foto | «Reconocido», la ficha con 4 datos y la confianza (cerca de 88 %) por encima de la marca del umbral (62,5 %) | «La confianza es la similitud con las fotos de referencia; la marca es el umbral, elegido en validación» |
| 2 | Tocar **«Escuchar»** | La app lee la ficha en voz alta | «Está pensada para personas con baja visión: letra grande y voz» |
| 3 | **«Escanear otro producto»** → **zapatilla** | Ficha de la zapatilla (cerca de 85 %) | — |
| 4 | Abrir **«Detalle técnico»** | Los 3 objetos más parecidos y la latencia | «Cada foto tarda unos 13 ms en el modelo, sin internet» |
| 5 | **«Escanear otro producto»** → **taza** | Ficha de la taza (cerca de 80 %) | — |
| 6 | **«Escanear otro producto»** → **objeto ajeno** (botella, mouse o calculadora) | «Producto no reconocido», **sin ficha**, con un consejo para sacar otra foto | «Si no supera el umbral, no muestra ninguna ficha: prefiere pedir otra foto antes que equivocarse» |
| 7 | **«Escanear otro producto»** | Vuelve a la cámara | Cierre de la demo |

Si sobra tiempo o lo pide el docente: la **llave** y los **AirPods** también funcionan, pero con menos margen (confianza cerca de 0,70 frente al umbral de 0,625). Sacar esas fotos con buena luz, a unos 30 o 40 cm. El botón **«?»** muestra los 5 objetos que reconoce la app.

## Consejos para que salga bien

- El objeto ocupando buena parte del recuadro, apoyado en la mesa, con buena luz y sin contraluz.
- Los **AirPods**, no tan de cerca: es uno de los dos errores que muestra la diapositiva 7.
- Como objeto ajeno, **no usar** otros auriculares, otra zapatilla ni otra caja de cereal: son los ajenos «parecidos», que a veces se aceptan (84,6 % de rechazo). Si el docente lo pide, presentarlo como la limitación conocida.
- Si un objeto propio sale «no reconocido», no es un fallo de la demo: es la app pidiendo otra foto en lugar de equivocarse. Decirlo así y sacar otra foto más cerca o con más luz.

## Si algo falla

| Problema | Qué hacer |
|---|---|
| El celular no abre la página | Usar el hotspot del iPhone (paso 3 de «En el aula») |
| Safari no muestra la cámara en vivo | La app muestra **«📷 Abrir cámara»**: usa la cámara del iPhone y funciona igual |
| No hay cable para proyectar | **Plan B:** hacer la demo en la compu, en `https://localhost:8000`, con la cámara web. Probarlo esta noche |
| No funciona ninguna cámara | **Plan C:** «Subir imagen» con las fotos de `demo_respaldo/` (en la compu) o desde Fotos del iPhone. Las fotos 1 a 5 dan ficha; la 6, la 7 y la 8 dan «no reconocido» |
| El autotest marca «!» | La app funciona igual; avisar y seguir |
| Dice «el puerto 8000 estaba ocupado» | No pasa nada: usa otro puerto y el QR ya lo incluye |

**Nunca** reemplazar la demo por un video: la rúbrica lo califica como «En desarrollo» (50 %).
