---
title: "«¿Qué es esto?»: un asistente con cámara para reconocer los objetos personales de la casa"
subtitle: "Informe ejecutivo"
author: "Diego Lewensztain · Visión por Computadora · Proyecto Integrador"
date: "Diciembre de 2026"
lang: es
---

![](figuras/app_reconocido_taza.png){width=38%}

::: {custom-style="Subtitle"}
Sacás una foto y la app te dice qué objeto es, dónde se guarda y cómo cuidarlo, en pantalla y en voz alta.
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## 1. El problema

Para una persona con baja visión, o para un adulto mayor, distinguir sus propios objetos no siempre es fácil. La llave del auto, los auriculares, una taza o una caja de cereal no tienen nada escrito que se pueda leer de cerca, y los que sí lo tienen lo traen en letra chica. Hoy esas personas se arreglan con el tacto o pidiendo ayuda. Eso les quita autonomía y genera errores cotidianos: objetos guardados en el lugar equivocado, productos que no se conservan bien o el tiempo perdido buscando algo que estaba a la vista.

Según la Organización Mundial de la Salud, al menos **2200 millones de personas** tienen algún problema de visión. Las aplicaciones de asistencia que existen reconocen objetos «en general» («una taza») y suelen depender de internet. No reconocen *tu* taza ni dicen dónde se guarda.

## 2. La propuesta de valor

**Una app web que, con solo sacar una foto, dice qué objeto personal es y muestra su ficha**: descripción, características, dónde se guarda y cómo cuidarlo. La app puede leer la ficha **en voz alta**. Si no está segura de qué objeto es, **lo dice** en lugar de equivocarse.

| Para el usuario | Para quien lo implementa |
|---|---|
| Identifica sus objetos sin ayuda, en 1 segundo, con el celular que ya tiene | No hay que etiquetar ni pegar códigos en los objetos |
| Escucha la ficha en voz alta, con letra grande y aviso por vibración | Un objeto nuevo se agrega con **10 a 20 fotos**, sin reentrenar el sistema |
| Nunca recibe la ficha de otro de sus objetos: ante la duda, la app pide otra foto | Funciona dentro de la casa, **sin internet ni servicios pagos**, y las fotos no salen del hogar |

## 3. Cómo funciona (en simple)

1. El usuario abre la app en el navegador del celular, centra el objeto en el recuadro y toca el botón.
2. La foto viaja por el Wi-Fi de la casa a una computadora del hogar.
3. Allí, un modelo de inteligencia artificial convierte la foto en una «huella visual» y la compara con las fotos de referencia de cada objeto, unas 60 por objeto, sacadas una sola vez.
4. Si la foto se parece lo suficiente a uno de los objetos, la app muestra su ficha y el porcentaje de confianza. Si no supera el umbral mínimo, responde «Producto no reconocido» y sugiere otra foto.
5. El botón **«Escanear otro producto»** vuelve a la cámara.

![Figura 1. La app en un celular: (a) cámara con recuadro guía; (b) objeto reconocido con su ficha y su confianza; (c) objeto ajeno, que no se reconoce; (d) retorno a la cámara.](figuras/app_flujo.png){width=100%}

El «motor» es un modelo público de Meta (DINOv2), entrenado con 142 millones de imágenes para captar la apariencia visual de los objetos. Como ya «sabe ver», no hace falta entrenarlo: alcanza con mostrarle fotos de referencia de cada objeto. Esa es la diferencia con la alternativa tradicional, que requiere reentrenar una red cada vez que cambia el inventario.

## 4. Resultados clave

La prueba se hizo con **648 fotos propias** de cinco objetos: auriculares AirPods Max, una caja de cereal, la llave del auto, una taza y una zapatilla. Se tomaron en tres sesiones, cada una sobre otra superficie y con otra luz, y el sistema se evaluó con fotos de una sesión que **nunca vio antes**: otra mesa, luz artificial en vez de natural y tres semanas después de las fotos de referencia. También se le mostraron **226 objetos ajenos**, como mouse, latas, cucharas y, a propósito, otras tazas, zapatillas y auriculares parecidos.

| Indicador | Meta | Resultado |
|---|:---:|:---:|
| Objetos propios identificados correctamente (sin umbral) | ≥ 90 % | **100 %** (170 de 170) |
| Objetos propios reconocidos y con ficha mostrada | ≥ 90 % | **98,8 %** |
| Objetos ajenos rechazados (no muestra ninguna ficha) | ≥ 80 % | **94,4 %**; 100 % de los objetos cotidianos |
| Veces que mostró la ficha de otro objeto propio | — | **0**, también con poca luz, desenfoque o foto rotada |
| Tiempo de respuesta | < 2 s | **0,013 s** de análisis por foto; 0,02–0,03 s de respuesta completa en la computadora (por Wi-Fi se suma el envío de la foto, de unos 150 KB) |

: Tabla 1. Resultados en fotos nuevas, nunca vistas por el sistema.

![Figura 2. Comparación con la alternativa tradicional, una red neuronal reentrenada con las mismas fotos.](figuras/ejecutivo_resultados.png){width=82%}

**Lectura de los resultados.** El sistema propuesto reconoce **casi 15 puntos más** de objetos propios que la alternativa tradicional y rechaza **10 puntos más** de objetos ajenos. Además no requiere entrenamiento. Sus únicos errores fueron de dos tipos:

- **Dos fotos de los auriculares tomadas muy de cerca, que no reconoció.** El usuario solo tiene que sacar otra foto.
- **Seis objetos ajenos muy parecidos a los propios que aceptó como propios:** otros auriculares, otras zapatillas y otra caja de cereal. Por eso cada ficha empieza con una descripción de rasgos visibles («gris plateado», «suela blanca») que permite confirmar el resultado.

## 5. Requisitos y costos de implementación

| Componente | Requisito | Costo estimado |
|---|---|---|
| Celular | Cualquier smartphone con cámara y navegador actualizado (Chrome o Safari) | Ninguno: se usa el del usuario |
| Servidor | Una computadora de la casa encendida (4 GB de RAM y un procesador de los últimos 5 años alcanzan); 1 GB de disco | Ninguno si ya existe. Una mini PC dedicada cuesta del orden de USD 150–250 |
| Red | Wi-Fi doméstico; no necesita internet después de la instalación | Ninguno |
| Software | Todo de código abierto: modelo DINOv2, ONNX Runtime, FastAPI | USD 0 en licencias |
| Puesta en marcha | Instalar el programa (unos 15 minutos) y sacar 10–20 fotos por objeto | 1–2 horas de un técnico o familiar |
| Mantenimiento | Editar las fichas, que son un archivo de texto, y sumar fotos si se agrega un objeto | Minutos por objeto |

: Tabla 2. Requisitos y costos estimados (valores orientativos de mercado).

**Privacidad:** las fotos se procesan en la computadora de la casa, en memoria, y no se guardan ni se envían a terceros.

## 6. Limitaciones

- **Alcance de la prueba:** se probó en una sola casa, con un solo celular (iPhone 14 Pro) y con cinco objetos. Falta validar con otros teléfonos y con más objetos.
- **Objetos muy parecidos:** objetos ajenos casi idénticos a los propios (otros auriculares de vincha, otra zapatilla negra) a veces se aceptan.
- **Objeto tapado:** si una parte grande del objeto queda tapada, la app no lo reconoce. Pide otra foto; no se equivoca.
- **Infraestructura:** hoy necesita una computadora encendida en la misma red Wi-Fi. Para usar la cámara en vivo hay que abrir la app con HTTPS (`python run.py app --https`).

## 7. Recomendaciones

1. **Piloto con 3 a 5 usuarios reales** con baja visión durante dos semanas. Medir cuánto tardan en identificar un objeto con y sin la app y qué tan útil resulta la lectura en voz alta.
2. **Sumar 30 a 50 fotos de objetos ajenos de la propia casa**, sobre todo los parecidos a los registrados, para ajustar el umbral de seguridad al hogar real.
3. **Registrar cada objeto con fotos variadas**: de cerca y de lejos, desde distintos ángulos y en los lugares donde suele estar. Más fotos de referencia mejoran sobre todo el rechazo de objetos ajenos.
4. **Versión sin servidor:** llevar el modelo al propio celular (versión comprimida de 22 MB), para que funcione sin computadora ni Wi-Fi.
5. **Alta de objetos desde la app:** un botón «Agregar objeto» que guíe la toma de 10 a 20 fotos y la carga de la ficha, para que la familia mantenga el sistema sin ayuda técnica.
