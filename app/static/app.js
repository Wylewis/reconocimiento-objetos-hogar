// Flujo: cámara -> foto -> /api/reconocer -> ficha (o "no reconocido") -> "Escanear otro producto" -> cámara
"use strict";

const $ = (s) => document.querySelector(s);
const video = $("#video");
const LADO_MAX = 1024; // la foto se reduce antes de enviarla (más rápido por Wi-Fi)

let info = null;
let stream = null;
let urlPrevia = null;
let ocupado = false;
let ultimoResultado = null;

// ------------------------------------------------- voz (accesibilidad)
// Lee el resultado con la síntesis de voz del navegador (sin internet). Pensado para personas con baja
// visión: además del texto grande, el celular "dice" qué producto es y su ficha.
const hayVoz = "speechSynthesis" in window;
let vozAuto = localStorage.getItem("vozAuto") === "1";

function textoParaLeer(r) {
  if (!r) return "";
  if (!r.reconocido) {
    return "Producto no reconocido. Acercate, centrá el objeto y probá de nuevo.";
  }
  const campos = Object.entries(r.producto.campos).map(([k, v]) => `${k}: ${v}`).join(". ");
  return `${r.producto.nombre}. ${campos}`;
}

function hablar(texto) {
  if (!hayVoz || !texto) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(texto);
  u.lang = "es-AR";
  const voz = speechSynthesis.getVoices().find((v) => v.lang?.startsWith("es"));
  if (voz) u.voice = voz;
  u.rate = 1.0;
  speechSynthesis.speak(u);
}

function actualizarBotonVoz() {
  const b = $("#btn-voz");
  b.hidden = !hayVoz;
  b.setAttribute("aria-pressed", String(vozAuto));
  b.textContent = vozAuto ? "🔊" : "🔈";
}

function mostrar(vista) {
  for (const v of ["camara", "procesando", "resultado"]) {
    $(`#vista-${v}`).hidden = v !== vista;
  }
  $("#error").hidden = true;
}

function error(msg) {
  $("#error").textContent = msg;
  $("#error").hidden = false;
}

const pct = (x) => `${(100 * x).toFixed(1)} %`;

// ---------------------------------------------------------------- cámara
async function iniciarCamara() {
  if (!navigator.mediaDevices?.getUserMedia || !window.isSecureContext) {
    modoCamaraNativa("Para ver la cámara en vivo se necesita https o localhost. "
      + "Igual podés tomar la foto con la cámara del dispositivo:");
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1440 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    $("#sin-camara").hidden = true;
    $("#btn-capturar").hidden = false;
    $("#btn-abrir-camara").hidden = true;
    $("#espaciador").hidden = false;
    ajustarGuia();
  } catch (e) {
    modoCamaraNativa("No se pudo acceder a la cámara en vivo (" + e.name + "). Usá la cámara del dispositivo:");
  }
}

function modoCamaraNativa(texto) {
  $("#sin-camara-texto").textContent = texto;
  $("#sin-camara").hidden = false;
  $("#guia").hidden = true;
  $("#btn-capturar").hidden = true;
  $("#btn-abrir-camara").hidden = false;
  $("#espaciador").hidden = true;
}

// Recuadro guía = la zona central que realmente analiza el modelo
function ajustarGuia() {
  const vw = video.videoWidth, vh = video.videoHeight;
  const ew = video.clientWidth, eh = video.clientHeight;
  if (!vw || !vh || !ew) return;
  const escala = Math.min(ew / vw, eh / vh); // object-fit: contain
  const lado = (info?.recorte ?? 0.875) * Math.min(vw, vh) * escala;
  const guia = $("#guia");
  guia.style.width = guia.style.height = `${lado}px`;
  guia.style.left = `${(ew - lado) / 2}px`;
  guia.style.top = `${(eh - lado) / 2}px`;
  guia.hidden = false;
}

function capturar() {
  if (ocupado || !video.videoWidth) return;
  const lienzo = $("#lienzo");
  const escala = Math.min(1, LADO_MAX / Math.max(video.videoWidth, video.videoHeight));
  lienzo.width = Math.round(video.videoWidth * escala);
  lienzo.height = Math.round(video.videoHeight * escala);
  lienzo.getContext("2d").drawImage(video, 0, 0, lienzo.width, lienzo.height);
  lienzo.toBlob((b) => enviar(b), "image/jpeg", 0.9);
}

async function reducirArchivo(archivo) {
  // createImageBitmap respeta la orientación EXIF. Si el navegador no puede decodificar (p. ej. HEIC
  // en Chrome), se manda el archivo original y lo decodifica el servidor.
  try {
    const bmp = await createImageBitmap(archivo, { imageOrientation: "from-image" });
    const escala = Math.min(1, LADO_MAX / Math.max(bmp.width, bmp.height));
    const lienzo = $("#lienzo");
    lienzo.width = Math.round(bmp.width * escala);
    lienzo.height = Math.round(bmp.height * escala);
    lienzo.getContext("2d").drawImage(bmp, 0, 0, lienzo.width, lienzo.height);
    return await new Promise((ok) => lienzo.toBlob(ok, "image/jpeg", 0.9));
  } catch {
    return archivo;
  }
}

async function alElegirArchivo(ev) {
  const archivo = ev.target.files?.[0];
  ev.target.value = "";
  if (archivo) enviar(await reducirArchivo(archivo));
}

// ---------------------------------------------------------- reconocimiento
async function enviar(blob) {
  if (ocupado || !blob) return;
  ocupado = true;
  if (urlPrevia) URL.revokeObjectURL(urlPrevia);
  urlPrevia = URL.createObjectURL(blob);
  $("#previa-procesando").src = urlPrevia;
  mostrar("procesando");
  const datos = new FormData();
  datos.append("imagen", blob, "foto.jpg");
  const t0 = performance.now();
  try {
    const r = await fetch("/api/reconocer", { method: "POST", body: datos });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Error ${r.status}`);
    const res = await r.json();
    res.latencia_total_ms = performance.now() - t0;
    mostrarResultado(res);
  } catch (e) {
    mostrar("camara");
    error("No se pudo reconocer la imagen: " + e.message);
  } finally {
    ocupado = false;
  }
}

function mostrarResultado(r) {
  $("#previa").src = urlPrevia;
  const estado = $("#estado");
  const ficha = $("#ficha");
  ficha.replaceChildren();

  if (r.reconocido) {
    estado.textContent = "Producto reconocido";
    estado.className = "insignia ok";
    $("#titulo").textContent = r.producto.nombre;
    for (const [campo, valor] of Object.entries(r.producto.campos)) {
      const div = document.createElement("div");
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = campo;
      dd.textContent = valor;
      div.append(dt, dd);
      ficha.append(div);
    }
    $("#consejo").hidden = true;
  } else {
    estado.textContent = "Producto no reconocido";
    estado.className = "insignia alerta";
    $("#titulo").textContent = "No pudimos identificar el producto";
    $("#consejo").textContent = "La confianza no alcanza el umbral, así que no mostramos ninguna ficha para no "
      + "equivocarnos. Probá otra vez: acercate, centrá el objeto en el recuadro y mejorá la luz.";
    $("#consejo").hidden = false;
  }

  const barra = $(".barra-conf");
  const escala = (x) => Math.max(0, Math.min(1, x)); // similitud coseno o probabilidad, ambas en [0, 1]
  $("#conf-valor").textContent = pct(r.confianza);
  $("#conf-relleno").style.width = `${100 * escala(r.confianza)}%`;
  $("#conf-umbral").style.left = `${100 * escala(r.umbral)}%`;
  barra.classList.toggle("baja", !r.reconocido);
  $("#conf-texto").textContent = `Umbral de aceptación: ${pct(r.umbral)}`;

  $("#ranking").replaceChildren(...r.ranking.map((x) => {
    const li = document.createElement("li");
    li.textContent = `${x.nombre}: ${pct(x.puntaje)}`;
    return li;
  }));
  $("#latencia").textContent = `Tiempo de respuesta: ${Math.round(r.latencia_total_ms)} ms en total `
    + `(modelo ${r.latencia_modelo_ms} ms, servidor ${r.latencia_servidor_ms} ms)`;
  $("#modelo").textContent = info ? `Modelo: ${info.detalle_modelo} · ${info.backend}` : "";
  ultimoResultado = r;
  $("#btn-escuchar").hidden = !hayVoz;
  mostrar("resultado");
  $("#btn-otro").focus();
  if (navigator.vibrate) navigator.vibrate(r.reconocido ? 80 : [60, 80, 60]); // aviso táctil
  if (vozAuto) hablar(textoParaLeer(r));
}

// Botón de retorno: limpia el resultado y vuelve a la cámara
function escanearOtro() {
  if (hayVoz) speechSynthesis.cancel();
  ultimoResultado = null;
  $("#ficha").replaceChildren();
  $("#ranking").replaceChildren();
  $("#previa").removeAttribute("src");
  if (urlPrevia) URL.revokeObjectURL(urlPrevia);
  urlPrevia = null;
  mostrar("camara");
  if (stream && !stream.active) iniciarCamara();
  requestAnimationFrame(ajustarGuia);
}

// ------------------------------------------------------------------ inicio
async function iniciar() {
  $("#btn-capturar").addEventListener("click", capturar);
  $("#btn-otro").addEventListener("click", escanearOtro);
  $("#subir").addEventListener("change", alElegirArchivo);
  $("#camara-nativa").addEventListener("change", alElegirArchivo);
  $("#btn-productos").addEventListener("click", () => $("#dialogo-productos").showModal());
  $("#btn-escuchar").addEventListener("click", () => hablar(textoParaLeer(ultimoResultado)));
  $("#btn-voz").addEventListener("click", () => {
    vozAuto = !vozAuto;
    localStorage.setItem("vozAuto", vozAuto ? "1" : "0");
    actualizarBotonVoz();
    if (vozAuto) hablar("Lectura en voz alta activada.");
  });
  actualizarBotonVoz();
  video.addEventListener("loadedmetadata", ajustarGuia);
  window.addEventListener("resize", ajustarGuia);
  document.addEventListener("keydown", (e) => {
    if (e.target.closest?.("input, textarea") || $("#dialogo-productos").open) return;
    if (!$("#vista-camara").hidden && (e.code === "Space" || e.code === "Enter")) { e.preventDefault(); capturar(); }
    else if (!$("#vista-resultado").hidden && (e.code === "Escape" || e.code === "Space")) { e.preventDefault(); escanearOtro(); }
  });

  try {
    info = await (await fetch("/api/info")).json();
    $("#entorno").textContent = info.entorno || "Reconocimiento visual";
    $("#lista-productos").replaceChildren(...info.productos.map((p) => {
      const li = document.createElement("li");
      li.textContent = p.nombre;
      return li;
    }));
  } catch {
    error("No se pudo conectar con el servidor.");
  }
  mostrar("camara");
  iniciarCamara();
}

iniciar();
