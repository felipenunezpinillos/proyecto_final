# =====================================================================================================
# app.py · Revisión de bolsas de orellana · Proyecto Setas (MINE-4210, Grupo 6)
#
# Aplicación local: corre en el computador de la finca y se abre en el navegador (http://127.0.0.1:8765).
# No envía fotos a internet. Internet solo hace falta la PRIMERA vez, para descargar los modelos de Hugging Face.
#
# Usa el paquete de producción de la V17 (carpeta modelo/): limpieza con Grounded-SAM (motor_v17.py, sin cambios)
# + sonda lineal sobre SigLIP 2 So400m (motor_sonda.py, 5 cabezas promediadas). La decisión sana/contaminada usa
# el umbral del paquete, el mismo con que se midió el desempeño en la otra finca.
#
# Uso:  python app.py                 (modelo real)
#       python app.py --sin-modelo    (solo para revisar la interfaz: resultados INVENTADOS, se avisa en pantalla)
#       python app.py --cpu           (fuerza CPU aunque haya GPU)
# =====================================================================================================
import argparse, base64, contextlib, io, json, logging, os, socket, sys, threading, time, traceback, urllib.request, webbrowser

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

try:                                   # fotos HEIC/HEIF de iPhone (opcional: si no está instalado, se pide JPG)
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC = True
except Exception:
    HEIC = False

# En Windows la consola puede no aceptar "✔" o tildes si la salida se redirige: nunca debe tumbar la app.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

AQUI = os.path.dirname(os.path.abspath(__file__))
CARPETA_MODELO = os.environ.get("SETAS_MODELO_DIR", os.path.join(AQUI, "modelo"))
PUERTO = int(os.environ.get("SETAS_PUERTO", "8765"))

# ---------------- ajustes de la app (editables en ajustes_app.json, sin tocar código) ----------------
AJUSTES_POR_DEFECTO = dict(
    umbral=None,          # None = el del paquete (config.json). Cambiarlo SOLO después de validar con fotos de la finca.
    margen_duda=0.10,     # puntajes a menos de esto del umbral se muestran como "Dudosa: revísela a mano"
)


def cargar_ajustes():
    a = dict(AJUSTES_POR_DEFECTO)
    ruta = os.path.join(AQUI, "ajustes_app.json")
    if os.path.exists(ruta):
        try:
            a.update({k: v for k, v in json.load(open(ruta, encoding="utf-8")).items() if k in a})
        except Exception as e:
            print("⚠ No se pudo leer ajustes_app.json, se usan los valores por defecto:", e)
    return a


ESPERA_TURNO = 90          # segundos que una foto espera su turno antes de pedir que se intente más tarde


class Ocupado(Exception):
    pass


# ---------------- el motor (carga en segundo plano para que la ventana abra de inmediato) ----------------
class Motor:
    def __init__(self, simulado=False, disp=None):
        self.simulado, self.disp = simulado, disp
        self.estado, self.mensaje = "cargando", "Preparando el sistema…"
        self.clf, self.cfg, self.umbral = None, {}, 0.5
        self.candado = threading.Lock()
        self.ajustes = cargar_ajustes()
        threading.Thread(target=self._cargar, daemon=True).start()

    def _cargar(self):
        try:
            self.cfg = json.load(open(os.path.join(CARPETA_MODELO, "config.json"), encoding="utf-8"))
            self.umbral = float(self.ajustes["umbral"] if self.ajustes["umbral"] is not None else self.cfg["umbral"])
            if self.simulado:
                time.sleep(1.5)
            else:
                self.mensaje = ("Cargando los modelos. La primera vez se descargan de internet (unos 5 GB) "
                                "y puede tardar varios minutos; después tarda menos de un minuto.")
                try:                   # la consola queda limpia para el operario (los errores sí se muestran)
                    import transformers, warnings
                    transformers.logging.set_verbosity_error()
                    warnings.filterwarnings("ignore", category=FutureWarning)
                except Exception:
                    pass
                sys.path.insert(0, CARPETA_MODELO)
                from motor_sonda import ClasificadorSonda
                import motor_v17
                self._limpiar = motor_v17.limpiar
                self.clf = self._crear_clasificador(ClasificadorSonda)
            self.estado, self.mensaje = "listo", "Listo"
            print(f"✔ Modelo listo ({'SIMULADO' if self.simulado else self.cfg.get('modelo')}) · umbral {self.umbral:.3f}")
        except Exception as e:
            traceback.print_exc()
            self.estado = "error"
            texto = f"{type(e).__name__}: {e}"
            if any(s in texto for s in ("connect", "LocalEntryNotFound", "offline", "resolve", "Connection")):
                self.mensaje = ("Este computador no tiene internet y los modelos todavía no se han descargado. "
                                "Conéctese a internet y vuelva a abrir la aplicación (solo hace falta la primera vez).")
            else:
                self.mensaje = ("No se pudo cargar el modelo. Revise que la carpeta 'modelo' esté completa y vuelva a abrir "
                                "la aplicación.")
            self.mensaje += f" (Detalle técnico: {texto.splitlines()[0][:160]})"

    def _crear_clasificador(self, ClasificadorSonda):
        """Primero intenta cargar SOLO desde este computador (modo sin conexión de Hugging Face): si los modelos ya se
        descargaron, abre en segundos aunque no haya internet (sin ese modo, sin red tarda ~2 min en reintentos).
        Si falta algún archivo (primera vez), lo intenta de nuevo con internet. Los pesos son los mismos en ambos casos."""
        try:
            import huggingface_hub.constants as hfc
        except Exception:
            return ClasificadorSonda(CARPETA_MODELO, self.disp)
        if hfc.HF_HUB_OFFLINE:                       # el usuario ya lo pidió por variable de entorno
            return ClasificadorSonda(CARPETA_MODELO, self.disp)
        hfc.HF_HUB_OFFLINE = True
        try:
            return ClasificadorSonda(CARPETA_MODELO, self.disp)
        except Exception as e:
            print(f"Faltan archivos de los modelos en este computador ({type(e).__name__}); se descargan de internet…")
            self.mensaje = ("Descargando los modelos de internet (unos 5 GB, solo la primera vez). "
                            "Puede tardar varios minutos; no cierre la ventana negra.")
        finally:
            hfc.HF_HUB_OFFLINE = False
        return ClasificadorSonda(CARPETA_MODELO, self.disp)

    # ---- nivel para el operario: semáforo alrededor del umbral ----
    def nivel(self, p):
        m = float(self.ajustes["margen_duda"])
        if p >= self.umbral + m:
            return "contaminada"
        if p >= self.umbral - m:
            return "dudosa"
        return "sana"

    # ---- turnos: el modelo atiende una foto a la vez (con URL pública pueden llegar varias personas) ----
    @contextlib.contextmanager
    def _turno(self):
        if not self.candado.acquire(timeout=ESPERA_TURNO):     # se toma UNA vez (Lock no es reentrante)
            raise Ocupado()
        try:
            yield
        finally:
            self.candado.release()

    # ---- una bolsa por foto ----
    def una_bolsa(self, img):
        with self._turno():
            if self.simulado:
                return _simular_una(img, self.umbral)
            # equivale a ClasificadorSonda.predecir(), pero conserva el informe completo de la limpieza
            entrada, inf = self._limpiar(img, self.clf.segmentador, self.clf.cfg["limpieza"])
            p = float(self.clf.probs([entrada])[0])
            return dict(prob=p, imagen_modelo=entrada, estado_limpieza=inf["estado"], n_bolsas=int(inf.get("n_bolsas", 1)),
                        tapa_quitada=bool(inf.get("tapa_quitada")), motivo_tapa=inf.get("motivo_tapa", ""),
                        frac_bolsa=float(inf.get("frac_bolsa", 0)))

    # ---- varias bolsas en una foto ----
    def varias(self, img):
        with self._turno():
            if self.simulado:
                return _simular_varias(img, self.umbral)
            return self.clf.analizar_foto(img)


# ---------------- modo --sin-modelo: resultados inventados para revisar la interfaz ----------------
def _verdor(img):
    import numpy as np
    a = np.asarray(img.convert("HSV").resize((64, 64)), dtype=float)
    return float(((a[..., 0] > 40) & (a[..., 0] < 130) & (a[..., 1] > 60)).mean())


def _cuadro(img, lado=384):
    img = img.convert("RGB"); L = max(img.size)
    c = Image.new("RGB", (L, L), (128, 128, 128)); c.paste(img, ((L - img.size[0]) // 2, (L - img.size[1]) // 2))
    return c.resize((lado, lado))


def _simular_una(img, umbral):
    time.sleep(0.6)
    p = min(0.98, 0.10 + 4.0 * _verdor(img))
    return dict(prob=p, imagen_modelo=_cuadro(img), estado_limpieza="ok", n_bolsas=1, tapa_quitada=False,
                motivo_tapa="(simulado)", frac_bolsa=0.5)


def _simular_varias(img, umbral):
    time.sleep(1.0)
    img = img.convert("RGB"); img.thumbnail((1024, 1024)); W, H = img.size
    bolsas = []
    for i in range(3):
        c = [int(W * (0.05 + 0.31 * i)), int(H * 0.2), int(W * (0.32 + 0.31 * i)), int(H * 0.85)]
        rec = img.crop(c); p = min(0.98, 0.10 + 4.0 * _verdor(rec))
        bolsas.append(dict(caja=c, prob_contaminada=p, clase="contaminada" if p >= umbral else "sana", imagen_modelo=_cuadro(rec)))
    return dict(bolsas=bolsas, conteo=dict(bolsas=3), foto=img)


# ---------------- utilidades de imagen ----------------
def abrir_foto(archivo):
    datos = archivo.read()
    if not datos:
        raise ValueError("El archivo está vacío.")
    try:
        img = Image.open(io.BytesIO(datos))
        img = ImageOps.exif_transpose(img)        # fotos de celular: respetar la orientación con que se tomaron
        return img.convert("RGB")
    except UnidentifiedImageError:
        raise ValueError("Este archivo no es una foto que se pueda leer. Use fotos JPG o PNG."
                         + ("" if HEIC else " (Las fotos HEIC de iPhone no se pueden leer en este equipo.)"))
    except Image.DecompressionBombError:
        raise ValueError("La foto tiene demasiados píxeles. Use la foto normal de la cámara del celular.")
    except (OSError, SyntaxError):
        raise ValueError("La foto está dañada o incompleta. Vuelva a copiarla o tómela de nuevo.")


def a_datos(img, lado=900, calidad=85):
    img = img.convert("RGB").copy(); img.thumbnail((lado, lado))
    b = io.BytesIO(); img.save(b, "JPEG", quality=calidad)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


COLORES = dict(contaminada=(200, 40, 40), dudosa=(225, 150, 0), sana=(40, 150, 70), repetir=(120, 120, 120))


def _fuente(tam):
    for f in ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "Arial.ttf"]:
        try:
            return ImageFont.truetype(f, tam)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=tam)   # Pillow ≥ 10.1: fuente incluida, del tamaño pedido
    except TypeError:
        return ImageFont.load_default()


def dibujar_cajas(foto, bolsas):
    img = foto.convert("RGB").copy(); d = ImageDraw.Draw(img)
    g = max(3, int(max(img.size) / 250)); f = _fuente(max(16, int(max(img.size) / 32)))
    for i, b in enumerate(bolsas, 1):
        x0, y0, x1, y1 = [int(v) for v in b["caja"]]; col = COLORES[b["nivel"]]
        d.rectangle([x0, y0, x1, y1], outline=col, width=g)
        t = str(i); tb = d.textbbox((0, 0), t, font=f); w, h = tb[2] - tb[0] + 14, tb[3] - tb[1] + 12
        d.rectangle([x0, y0, x0 + w, y0 + h], fill=col)
        d.text((x0 + 7, y0 + 4 - tb[1]), t, fill="white", font=f)
    return img


# ---------------- mensajes para el operario ----------------
ACCION = dict(
    contaminada="Sepárela de las demás y revísela. Si confirma moho, retírela del cuarto de incubación.",
    dudosa="El sistema no está seguro. Revísela usted a mano.",
    sana="No se ven señales de contaminación. Siga con la revisión normal.",
    repetir="No encontré ninguna bolsa en esta foto. Tómela de nuevo de cerca, con la bolsa en el centro.",
)


def sin_bolsa(r):
    # la limpieza (motor_v17) no encontró ninguna bolsa: no tiene sentido mostrar Sana/Contaminada
    return r["estado_limpieza"].startswith("no encontró la bolsa")


def avisos_una(r):
    av = []
    if r["estado_limpieza"] != "ok" and not sin_bolsa(r):
        lim = MOTOR.clf.cfg["limpieza"] if MOTOR.clf is not None else {}
        if r["frac_bolsa"] > lim.get("area_bolsa_max", 0.98):
            av.append("La bolsa llena toda la foto y no pude separarla del fondo, así que este resultado es menos confiable. "
                      "Aléjese un poco para que se vea la bolsa completa.")
        elif r["frac_bolsa"] < lim.get("area_bolsa_min", 0.15):
            av.append("La bolsa se ve muy pequeña en la foto, así que este resultado es menos confiable. "
                      "Tome la foto más de cerca, con la bolsa en el centro.")
        else:
            av.append("No pude separar bien la bolsa del fondo, así que este resultado es menos confiable. "
                      "Tome la foto más de cerca, con la bolsa en el centro.")
    if r["n_bolsas"] > 1:
        av.append(f"Parece que hay {r['n_bolsas']} bolsas en la foto. Solo revisé la del centro. "
                  "Para revisar todas, use la pestaña «Foto con varias bolsas».")
    return av


# ---------------- servidor ----------------
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
MOTOR = None


@app.get("/")
def inicio():
    return send_from_directory(os.path.join(AQUI, "interfaz"), "index.html")


@app.get("/interfaz/<path:f>")
def estaticos(f):
    return send_from_directory(os.path.join(AQUI, "interfaz"), f)


@app.get("/api/estado")
def estado():
    return jsonify(estado=MOTOR.estado, mensaje=MOTOR.mensaje, simulado=MOTOR.simulado,
                   modelo=MOTOR.cfg.get("modelo", ""), umbral=MOTOR.umbral, margen=MOTOR.ajustes["margen_duda"],
                   dispositivo=(MOTOR.clf.disp if MOTOR.clf is not None else ("simulado" if MOTOR.simulado else "")))


def _listo():
    if MOTOR.estado != "listo":
        return jsonify(error="El sistema todavía se está preparando. Espere a que diga «Listo» e intente de nuevo."), 503
    if "foto" not in request.files:
        return jsonify(error="No llegó ninguna foto."), 400
    return None


@app.post("/api/una")
def api_una():
    e = _listo()
    if e: return e
    try:
        img = abrir_foto(request.files["foto"])
        t0 = time.perf_counter(); r = MOTOR.una_bolsa(img); seg = time.perf_counter() - t0
        n = "repetir" if sin_bolsa(r) else MOTOR.nivel(r["prob"])
        return jsonify(nivel=n, accion=ACCION[n], avisos=avisos_una(r),
                       puntaje=round(r["prob"], 4), umbral=MOTOR.umbral, margen=MOTOR.ajustes["margen_duda"],
                       clase_modelo="contaminada" if r["prob"] >= MOTOR.umbral else "sana",
                       foto=a_datos(img), vista_modelo=a_datos(r["imagen_modelo"], 384),
                       tecnico=dict(limpieza=r["estado_limpieza"], tapa=r["motivo_tapa"], bolsa_en_foto=f"{r['frac_bolsa']:.0%}",
                                    bolsas_grandes=r["n_bolsas"], segundos=round(seg, 1)))
    except Ocupado:
        return jsonify(error="El sistema está revisando fotos de otra persona. Intente de nuevo en un minuto."), 503
    except ValueError as ex:
        return jsonify(error=str(ex)), 400
    except Exception as ex:
        traceback.print_exc()
        return jsonify(error=f"Ocurrió un problema al analizar la foto ({type(ex).__name__}). Intente con otra foto."), 500


@app.post("/api/varias")
def api_varias():
    e = _listo()
    if e: return e
    try:
        img = abrir_foto(request.files["foto"])
        t0 = time.perf_counter(); r = MOTOR.varias(img); seg = time.perf_counter() - t0
        bolsas = []
        for b in r["bolsas"]:
            n = MOTOR.nivel(float(b["prob_contaminada"]))
            bolsas.append(dict(caja=b["caja"], nivel=n, puntaje=round(float(b["prob_contaminada"]), 4), imagen_modelo=b["imagen_modelo"]))
        marcada = dibujar_cajas(r["foto"], bolsas)
        conteo = {k: sum(b["nivel"] == k for b in bolsas) for k in ("contaminada", "dudosa", "sana")}
        return jsonify(foto=a_datos(marcada, 1200), conteo=conteo, total=len(bolsas), segundos=round(seg, 1),
                       umbral=MOTOR.umbral, margen=MOTOR.ajustes["margen_duda"],
                       bolsas=[dict(numero=i, nivel=b["nivel"], accion=ACCION[b["nivel"]], puntaje=b["puntaje"],
                                    vista_modelo=a_datos(b["imagen_modelo"], 256)) for i, b in enumerate(bolsas, 1)])
    except Ocupado:
        return jsonify(error="El sistema está revisando fotos de otra persona. Intente de nuevo en un minuto."), 503
    except ValueError as ex:
        return jsonify(error=str(ex)), 400
    except Exception as ex:
        traceback.print_exc()
        return jsonify(error=f"Ocurrió un problema al analizar la foto ({type(ex).__name__}). Intente con otra foto."), 500


@app.errorhandler(413)
def muy_grande(_):
    return jsonify(error="La foto es demasiado pesada (máximo 40 MB)."), 413


def _es_esta_app(puerto):
    """¿Ya hay una copia de esta app abierta en ese puerto? (p. ej. el operario abrió el lanzador dos veces)"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{puerto}/api/estado", timeout=2) as r:
            return "estado" in json.load(r)
    except Exception:
        return False


def _elegir_puerto(desde, intentos=20):
    """Devuelve (puerto, ya_abierta): el primer puerto libre desde `desde`, o el de una copia de esta app que ya corre."""
    for p in range(desde, desde + intentos):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            ocupado = s.connect_ex(("127.0.0.1", p)) == 0
        if ocupado:
            if _es_esta_app(p):
                return p, True
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if os.name != "nt":     # igual que el servidor de Flask: un puerto con conexiones viejas (TIME_WAIT) sí sirve
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
                return p, False
            except OSError:
                continue
    return None, False


def main():
    global MOTOR
    ap = argparse.ArgumentParser(description="Revisión de bolsas de orellana")
    ap.add_argument("--sin-modelo", action="store_true", help="resultados inventados, solo para revisar la interfaz")
    ap.add_argument("--cpu", action="store_true", help="usar CPU aunque haya GPU")
    ap.add_argument("--no-abrir", action="store_true", help="no abrir el navegador automáticamente")
    a = ap.parse_args()

    puerto, ya_abierta = _elegir_puerto(PUERTO)
    if ya_abierta:
        url = f"http://127.0.0.1:{puerto}"
        print(f"La aplicación ya está abierta en otra ventana. Se abre el navegador en {url}")
        if not a.no_abrir:
            webbrowser.open(url)
        return
    if puerto is None:
        print(f"No hay un puerto libre entre {PUERTO} y {PUERTO + 19}. Cierre otros programas e intente de nuevo.")
        sys.exit(1)
    if puerto != PUERTO:
        print(f"El puerto {PUERTO} lo usa otro programa; se usará el {puerto}.")

    logging.getLogger("werkzeug").setLevel(logging.ERROR)       # sin una línea por cada consulta del navegador
    MOTOR = Motor(simulado=a.sin_modelo, disp="cpu" if a.cpu else None)
    url = f"http://127.0.0.1:{puerto}"
    print("=" * 70, f"\n Revisión de bolsas de orellana\n Abra en el navegador: {url}\n No cierre esta ventana mientras use la aplicación.\n", "=" * 70)
    if not a.no_abrir:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=puerto, debug=False, threaded=True)


if __name__ == "__main__":
    main()
