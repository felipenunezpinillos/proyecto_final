// Interfaz de la app de revisión de bolsas de orellana (sin librerías externas: funciona sin internet)
const $ = (id) => document.getElementById(id);
const NOMBRE = { contaminada: "Contaminada", dudosa: "Dudosa", sana: "Sana", repetir: "Repita la foto" };
let LISTO = false, OCUPADO = false;
// ¿se abrió desde internet (URL pública) o en el mismo computador donde corre el programa?
const REMOTO = !["127.0.0.1", "localhost", "::1", "[::1]"].includes(location.hostname);
const TXT = REMOTO ? {
  esperando: "Esperando al sistema…",
  cerrado: "Se perdió la conexión con el sistema. Recargue la página en unos minutos.",
  conexion: "Se perdió la conexión con el sistema. Revise su internet o recargue la página en unos minutos.",
  raro: "El sistema no respondió bien. Intente de nuevo en un momento.",
  estadoCerrado: "Sin conexión",
} : {
  esperando: "Esperando al programa… (no cierre la ventana negra)",
  cerrado: "Se cerró el programa (la ventana negra). Vuelva a abrir la aplicación para seguir revisando.",
  conexion: "Se perdió la conexión con el programa. ¿Se cerró la ventana negra? Vuelva a abrir la aplicación.",
  raro: "El programa no respondió bien. Revise la ventana negra.",
  estadoCerrado: "Programa cerrado",
};
if (matchMedia("(pointer: coarse)").matches) {       // celular o tableta: no se arrastra ni se hace clic
  document.querySelector("#zonaUna .zona-titulo").textContent = "Toque aquí para tomar o elegir las fotos";
  document.querySelector("#zonaVarias .zona-titulo").textContent = "Toque aquí para tomar o elegir la foto";
}
if (REMOTO) {
  document.getElementById("privacidad").innerHTML =
    "Las fotos se envían por internet al computador que hace el análisis, <b>solo para revisarlas: no se guardan</b>.";
}
let resultados = [];          // revisión de una bolsa por foto (para ordenar y exportar)

// ---------------- pestañas ----------------
document.querySelectorAll(".pestana").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".pestana").forEach((x) => x.classList.toggle("activa", x === b));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("activo", p.id === "p-" + b.dataset.p));
}));

function aviso(t, ms = 5000) {
  const e = $("toast"); e.textContent = t; e.classList.remove("oculto");
  clearTimeout(aviso._t); aviso._t = setTimeout(() => e.classList.add("oculto"), ms);
}
const num = (x, d = 2) => Number(x).toLocaleString("es-CO", { minimumFractionDigits: d, maximumFractionDigits: d });
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---------------- estado del modelo ----------------
async function revisarEstado() {
  try {
    const r = await (await fetch("/api/estado")).json();
    const e = $("estado");
    e.className = "estado " + r.estado;
    $("estadoTxt").textContent = r.estado === "listo" ? "Listo para revisar" : r.estado === "error" ? "Error al cargar" : "Preparando…";
    $("cargandoTxt").textContent = r.mensaje;
    $("avisoSimulado").classList.toggle("oculto", !r.simulado);
    if (r.estado === "listo") {
      LISTO = true; $("cargando").classList.add("oculto"); bloquear(OCUPADO);
      $("pieTecnico").textContent = `Datos técnicos: modelo ${r.modelo}${r.simulado ? " (SIMULADO)" : ""} · límite ${num(r.umbral, 3)} · zona dudosa ±${num(r.margen, 2)} · ${r.dispositivo}`;
      setTimeout(latido, 5000);
      return;
    }
    if (r.estado === "error") {
      $("cargando").querySelector(".girador").style.display = "none";
      $("cargando").querySelector("b").textContent = "No se pudo preparar el sistema";
      return;
    }
  } catch (_) { $("cargandoTxt").textContent = TXT.esperando; }
  setTimeout(revisarEstado, 1500);
}
function bloquear(si) { ["zonaUna", "zonaVarias"].forEach((z) => $(z).classList.toggle("bloqueada", si)); }
bloquear(true); revisarEstado();

// ---------------- ¿sigue abierto el programa? (si cierran la ventana negra, avisar) ----------------
let DESCONECTADO = false;
async function latido() {
  let ok = false;
  try { ok = (await fetch("/api/estado", { cache: "no-store" })).ok; } catch (_) { ok = false; }
  if (!ok && !DESCONECTADO) {
    DESCONECTADO = true; LISTO = false; bloquear(true);
    $("estado").className = "estado error"; $("estadoTxt").textContent = TXT.estadoCerrado;
    aviso(TXT.cerrado, 15000);
  } else if (ok && DESCONECTADO) {
    DESCONECTADO = false; LISTO = true; bloquear(OCUPADO);
    $("estado").className = "estado listo"; $("estadoTxt").textContent = "Listo para revisar";
  }
  setTimeout(latido, 5000);
}

// ---------------- tiempo estimado (en CPU cada foto tarda varios segundos) ----------------
let SEG_FOTO = null;                       // promedio medido en este computador durante esta sesión
const duracion = (s) => s < 60 ? `${Math.max(5, Math.round(s / 5) * 5)} segundos` : `${Math.round(s / 60)} minuto${Math.round(s / 60) > 1 ? "s" : ""}`;
function anotarTiempo(s) { SEG_FOTO = SEG_FOTO === null ? s : 0.7 * SEG_FOTO + 0.3 * s; }

// ---------------- arrastrar y soltar ----------------
function prepararZona(zona, input, alSoltar) {
  ["dragenter", "dragover"].forEach((ev) => zona.addEventListener(ev, (e) => { e.preventDefault(); zona.classList.add("encima"); }));
  ["dragleave", "drop"].forEach((ev) => zona.addEventListener(ev, (e) => { e.preventDefault(); zona.classList.remove("encima"); }));
  zona.addEventListener("drop", (e) => alSoltar([...e.dataTransfer.files]));
  input.addEventListener("change", () => { alSoltar([...input.files]); input.value = ""; });
}
const soloFotos = (fs) => {
  const ok = fs.filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp|tiff?|heic|heif)$/i.test(f.name));
  if (ok.length < fs.length) aviso(`Se ignoraron ${fs.length - ok.length} archivo(s) que no son fotos.`);
  return ok;
};

async function enviar(ruta, archivo) {
  if (archivo.size > 40 * 1024 * 1024) throw new Error("La foto pesa más de 40 MB. Use la foto normal de la cámara del celular.");
  const fd = new FormData(); fd.append("foto", archivo);
  let r;
  try { r = await fetch(ruta, { method: "POST", body: fd }); }
  catch (_) { throw new Error(TXT.conexion); }
  let j; try { j = await r.json(); } catch (_) { j = { error: TXT.raro }; }
  if (!r.ok || j.error) throw new Error(j.error || "Error desconocido");
  return j;
}

// ---------------- barra de riesgo ----------------
function barraRiesgo(p, u, m) {
  const a = Math.max(0, (u - m) * 100), b = Math.min(100, (u + m) * 100);
  const fondo = `linear-gradient(90deg, var(--verde) 0%, #7fbf8f ${a}%, var(--ambar) ${a}%, var(--ambar) ${b}%, #e08a84 ${b}%, var(--rojo) 100%)`;
  return `<div class="riesgo"><div class="riesgo-et"><span>Riesgo bajo</span><span>Riesgo alto</span></div>
    <div class="riesgo-barra" style="background:${fondo}"><span class="marcador" style="left:${Math.min(99.5, Math.max(0.5, p * 100))}%"></span></div></div>`;
}

// ---------------- UNA BOLSA POR FOTO ----------------
prepararZona($("zonaUna"), $("archivosUna"), async (fs) => {
  fs = soloFotos(fs);
  if (!fs.length) return;
  if (!LISTO) return aviso("El sistema todavía se está preparando. Espere a que diga «Listo».");
  if (OCUPADO) return aviso("Espere a que termine la revisión en curso.");
  OCUPADO = true; bloquear(true);
  $("progresoUna").classList.remove("oculto");
  for (let i = 0; i < fs.length; i++) {
    const t0 = performance.now();
    const texto = () => {
      const seg = (performance.now() - t0) / 1000;
      let t = `Revisando foto ${i + 1} de ${fs.length}… (${Math.floor(seg)} s)`;
      if (SEG_FOTO !== null) t += ` · faltan unos ${duracion(Math.max(0, SEG_FOTO * (fs.length - i) - seg))}`;
      else if (i === 0) t += " · cada foto tarda varios segundos; al terminar la primera se calcula cuánto falta";
      $("progTxtUna").textContent = t;
      // la barra avanza dentro de cada foto según el tiempo que suele tardar (sin pasar del 95 % de esa foto)
      const dentro = SEG_FOTO ? Math.min(0.95, seg / SEG_FOTO) : 0;
      $("progBarUna").style.width = `${((i + dentro) / fs.length) * 100}%`;
    };
    texto(); const reloj = setInterval(texto, 1000);
    try {
      const r = await enviar("/api/una", fs[i]);
      anotarTiempo((performance.now() - t0) / 1000);
      resultados.push({ ...r, archivo: fs[i].name, hora: new Date() });
    } catch (e) {
      resultados.push({ fallo: e.message, archivo: fs[i].name, hora: new Date(), puntaje: -1 });
    }
    clearInterval(reloj);
    pintarUna();
  }
  $("progBarUna").style.width = "100%";
  setTimeout(() => $("progresoUna").classList.add("oculto"), 500);
  OCUPADO = false; bloquear(!LISTO);
});

function tarjeta(r) {
  if (r.fallo) return `<article class="bolsa fallo"><div class="info"><div class="cabeza"><span class="sello" style="background:#eee;color:#555">No se pudo revisar</span>
    <span class="nombre">${esc(r.archivo)}</span></div><p class="accion">${esc(r.fallo)}</p></div></article>`;
  const t = r.tecnico;
  const av = r.avisos.length ? `<div class="avisos">${r.avisos.map((a) => `<p>⚠ ${esc(a)}</p>`).join("")}</div>` : "";
  const extra = r.nivel === "dudosa" ? ` (está cerca del límite; por poco el sistema la consideraría ${r.clase_modelo === "contaminada" ? "contaminada" : "sana"})` : "";
  return `<article class="bolsa n-${r.nivel}">
    <figure class="fig"><img src="${r.foto}" alt="Foto"><figcaption>Su foto</figcaption></figure>
    <figure class="fig modelo"><img src="${r.vista_modelo}" alt="Lo que miró el sistema"><figcaption>Lo que miró el sistema</figcaption></figure>
    <div class="info">
      <div class="cabeza"><span class="sello s-${r.nivel}">${NOMBRE[r.nivel]}</span><span class="nombre" title="${esc(r.archivo)}">${esc(r.archivo)}</span></div>
      <p class="accion">${esc(r.accion)}${esc(extra)}</p>
      ${r.nivel === "repetir" ? "" : barraRiesgo(r.puntaje, r.umbral, r.margen)}
      ${av}
      <details><summary>Detalles técnicos</summary><table>
        <tr><td>Puntaje del modelo</td><td>${num(r.puntaje, 3)} (límite ${num(r.umbral, 3)}; no es una probabilidad calibrada)</td></tr>
        <tr><td>Decisión del modelo con el límite</td><td>${r.clase_modelo}</td></tr>
        <tr><td>Separación del fondo</td><td>${esc(t.limpieza)} · la bolsa ocupa ${esc(t.bolsa_en_foto)} de la foto</td></tr>
        <tr><td>Tapa</td><td>${esc(t.tapa)}</td></tr>
        <tr><td>Tiempo</td><td>${num(t.segundos, 1)} s</td></tr>
      </table></details>
    </div></article>`;
}

// orden de triaje: mayor riesgo arriba; las fotos para repetir y las que fallaron, al final
const prioridad = (r) => r.fallo ? -2 : r.nivel === "repetir" ? -1 : r.puntaje;

function pintarUna() {
  resultados.sort((a, b) => prioridad(b) - prioridad(a));
  $("listaUna").innerHTML = resultados.map(tarjeta).join("");
  const c = (n) => resultados.filter((r) => r.nivel === n).length;
  const fallos = resultados.filter((r) => r.fallo).length + c("repetir");
  $("nTotal").textContent = resultados.length - fallos; $("nFallo").textContent = fallos; $("chipFallo").classList.toggle("oculto", !fallos); $("nCont").textContent = c("contaminada");
  $("nDud").textContent = c("dudosa"); $("nSana").textContent = c("sana");
  $("resumenUna").classList.toggle("oculto", !resultados.length);
  $("ordenNota").classList.toggle("oculto", resultados.length < 2);
}

$("btnLimpiarUna").addEventListener("click", () => {
  if (resultados.length && !confirmarLimpiar()) return;
  resultados = []; pintarUna();
});
function confirmarLimpiar() { return window.confirm("¿Borrar los resultados de esta revisión? Si los necesita, descargue antes el resumen."); }

$("btnCsv").addEventListener("click", () => {
  const filas = [["Foto", "Resultado", "Qué hacer", "Puntaje", "Límite", "Avisos", "Fecha y hora"]];
  resultados.forEach((r) => filas.push(r.fallo
    ? [r.archivo, "No se pudo revisar", r.fallo, "", "", "", r.hora.toLocaleString("es-CO")]
    : [r.archivo, NOMBRE[r.nivel], r.accion, num(r.puntaje, 3), num(r.umbral, 3), r.avisos.join(" | "), r.hora.toLocaleString("es-CO")]));
  const csv = "﻿" + filas.map((f) => f.map((x) => `"${String(x).replace(/"/g, '""')}"`).join(";")).join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  a.download = `revision_bolsas_${new Date().toISOString().slice(0, 10)}.csv`; a.click();
});

// ---------------- VARIAS BOLSAS ----------------
prepararZona($("zonaVarias"), $("archivoVarias"), async (fs) => {
  fs = soloFotos(fs);
  if (!fs.length) return;
  if (fs.length > 1) aviso("En esta pestaña se revisa una foto a la vez. Se usará la primera.");
  if (!LISTO) return aviso("El sistema todavía se está preparando. Espere a que diga «Listo».");
  if (OCUPADO) return aviso("Espere a que termine la revisión en curso.");
  OCUPADO = true; bloquear(true);
  $("progresoVarias").classList.remove("oculto"); $("resVarias").innerHTML = "";
  const t0 = performance.now();
  const reloj = setInterval(() => { $("progTxtVarias").textContent = `Buscando y revisando las bolsas… (${Math.floor((performance.now() - t0) / 1000)} s)`; }, 1000);
  try { pintarVarias(await enviar("/api/varias", fs[0]), fs[0].name); }
  catch (e) { $("resVarias").innerHTML = `<div class="nota">No se pudo revisar la foto: ${esc(e.message)}</div>`; }
  clearInterval(reloj); $("progTxtVarias").textContent = "Buscando y revisando las bolsas…";
  $("progresoVarias").classList.add("oculto"); OCUPADO = false; bloquear(!LISTO);
});

function pintarVarias(r, nombre) {
  if (!r.total) {
    $("resVarias").innerHTML = `<div class="varias"><div class="grande"><img src="${r.foto}" alt="Foto"></div>
      <div class="tarjeta"><h2>No encontré bolsas en esta foto</h2><p>Pruebe con una foto más cercana, donde cada bolsa se vea grande,
      o use la pestaña «Revisar bolsas» con una foto por bolsa.</p></div></div>`;
    return;
  }
  const c = r.conteo;
  const orden = [...r.bolsas].sort((a, b) => b.puntaje - a.puntaje);
  const revisar = orden.filter((b) => b.nivel !== "sana").map((b) => b.numero);
  $("resVarias").innerHTML = `<div class="varias">
    <div class="grande"><img src="${r.foto}" alt="Foto con las bolsas numeradas"><p class="tenue">${esc(nombre)} · ${num(r.segundos, 1)} s</p></div>
    <div class="tarjeta">
      <h2>Encontré ${r.total} bolsa${r.total > 1 ? "s" : ""}</h2>
      <div class="conteos">
        <span class="chip chip-contaminada"><b>${c.contaminada}</b> contaminadas</span>
        <span class="chip chip-dudosa"><b>${c.dudosa}</b> dudosas</span>
        <span class="chip chip-sana"><b>${c.sana}</b> sanas</span>
      </div>
      <p>${revisar.length ? `Revise primero: <b>bolsa${revisar.length > 1 ? "s" : ""} ${revisar.join(", ")}</b>.` : "No se ven señales de contaminación en las bolsas encontradas."}</p>
      <div class="nota">⚠ Compare el número de bolsas marcadas con las que ve en la foto. Si faltan, el sistema no las encontró
        (pasa con bolsas pequeñas o muy juntas): tómeles una foto a cada una y use la pestaña «Revisar bolsas».</div>
      <div class="mini">${orden.map((b) => `<div class="m n-${b.nivel}"><img src="${b.vista_modelo}" alt="Bolsa ${b.numero}">
        <b>Bolsa ${b.numero}</b><span class="sello s-${b.nivel}">${NOMBRE[b.nivel]}</span></div>`).join("")}</div>
    </div></div>`;
}
