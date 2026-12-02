
# =====================================================================================================
# motor_v17.py · Proyecto Setas (MINE-4210, Grupo 6)
# Limpieza de la foto (Grounded-SAM o SAM 3) + clasificador zero-shot (CLIP / SigLIP 2).
# El cuaderno V17 usa EXACTAMENTE este archivo, y el paquete de producción lo trae copiado:
# así la foto que llega a la aplicación pasa por la misma transformación que se evaluó.
# =====================================================================================================
import json, os
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image as PILImage
from scipy import ndimage

GRIS = 128   # color con que se pinta lo que se quita (fondo y papel)

# ---------------- parámetros de la limpieza (todos visibles y guardados en el paquete) ----------------
LIMPIEZA_POR_DEFECTO = dict(
    lado_max=1024,                # la foto se reduce a este lado mayor antes de segmentar (más rápido, igual de bueno)
    frase_bolsa="plastic bag",    # lo que se le pide encontrar al segmentador
    frases_tapa=["white paper", "cap", "rubber band"],   # la TAPA de la bolsa: papel, tela o algodón, con su liga
    frase_hongo="mushroom",       # para detectar fructificación (setas ya formadas): esas fotos NO se usan
    buscar_hongos=True,           # en Roboflow (bolsas en incubación) se apaga: allí el "hongo" es el micelio
    hongo_micelio_frac=0.25,      # un "hongo" que cubre más del 25 % de la bolsa y está dentro de ella es MICELIO, no setas
    tapa_area_min=0.02,           # la tapa se quita si ocupa entre el 2 % y el 45 % de la bolsa
    tapa_area_max=0.45,
    proteger_verde=True,          # los píxeles verdes (posible moho) NUNCA se quitan, aunque caigan en la "tapa"
    area_instancia_min=0.03,      # una bolsa debe ocupar al menos el 3 % de la foto para contarse
    iou_duplicado=0.5,            # dos máscaras que se solapan más del 50 % son la misma bolsa
    bolsa_grande_frac=0.25,       # para el conteo de un recorte: bolsas de al menos 1/4 del tamaño de la principal
    hongo_sobre_tapa_max=0.30,    # un "hongo" que cae más de un 30 % sobre la tapa ES la tapa, no un hongo
    contenida_min=0.80,           # una máscara dentro de otra en más de un 80 % es la misma bolsa (o la otra es un grupo)
    umbral_dino=0.30,             # Grounding DINO: confianza mínima de una caja
    umbral_texto_dino=0.25,
    umbral_sam3=0.40,             # SAM 3: confianza mínima de una máscara
    area_bolsa_min=0.15,          # la bolsa debe ocupar entre el 15 % y el 98 % de la imagen; si no, no se quita el fondo
    area_bolsa_max=0.98,
    tapa_dilatar=2,               # se agranda 2 px el borde de la tapa para no dejar un filo
    lado_salida=384,              # tamaño de la imagen limpia que se guarda (cada modelo la reescala a su entrada)
    version_limpieza="v17c",      # cambia la firma: obliga a rehacer la limpieza cuando cambia el código
)

MODELOS_SEGMENTACION = {
    "grounded_sam": dict(nombre="Grounded-SAM (Grounding DINO + SAM 2)",
                         detector="IDEA-Research/grounding-dino-tiny", segmentador="facebook/sam2.1-hiera-small"),
    "sam3": dict(nombre="SAM 3 (texto → máscara en un solo modelo)", segmentador="facebook/sam3"),
}

# ---------------- modelos zero-shot comparados ----------------
MODELOS_ZS = {
    "clip_b32":       dict(id="openai/clip-vit-base-patch32",       familia="clip",   nombre="CLIP ViT-B/32 (OpenAI)", simplicidad=0),
    "siglip2_b16":    dict(id="google/siglip2-base-patch16-224",    familia="siglip", nombre="SigLIP 2 B/16 (Google)", simplicidad=1),
    "clip_l14":       dict(id="openai/clip-vit-large-patch14",      familia="clip",   nombre="CLIP ViT-L/14 (OpenAI)", simplicidad=2),
    "siglip2_so400m": dict(id="google/siglip2-so400m-patch14-384",  familia="siglip", nombre="SigLIP 2 So400m/14 (Google)", simplicidad=3),
}


def cuadrar(img, lado=None, color=GRIS):
    """Pone la imagen en un cuadrado gris SIN recortarla (así ningún modelo corta los bordes de la bolsa)."""
    img = img.convert("RGB")
    w, h = img.size
    L = max(w, h)
    lienzo = PILImage.new("RGB", (L, L), (color,) * 3)
    lienzo.paste(img, ((L - w) // 2, (L - h) // 2))
    return lienzo.resize((lado, lado), PILImage.BICUBIC) if lado else lienzo


def reducir(img, lado_max):
    img = img.convert("RGB")
    if max(img.size) > lado_max:
        img = img.copy()
        img.thumbnail((lado_max, lado_max), PILImage.BICUBIC)
    return img


def pieza_central(m):
    """Limpia una máscara: quita motas, se queda con la pieza del centro (o la más grande) y rellena huecos."""
    m = ndimage.binary_opening(m, iterations=2)
    et, n = ndimage.label(m)
    if n == 0:
        return m
    h, w = m.shape
    p = et[h // 2, w // 2]
    if p == 0:
        p = int(np.argmax(ndimage.sum(m, et, range(1, n + 1)))) + 1
    return ndimage.binary_fill_holes(et == p)


def _caja_de(m):
    ys, xs = np.where(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None


class Segmentador:
    """Encuentra la bolsa y el papel blanco con texto.
    cadena='grounded_sam': Grounding DINO pone cajas a partir de frases y SAM 2 convierte cada caja en una máscara exacta.
    cadena='sam3': SAM 3 recibe la frase y devuelve directamente las máscaras."""

    def __init__(self, cadena, disp="cpu", dtype=torch.float32):
        self.cadena, self.disp, self.dtype = cadena, disp, dtype
        info = MODELOS_SEGMENTACION[cadena]
        if cadena == "grounded_sam":
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Model, Sam2Processor
            self.proc_dino = AutoProcessor.from_pretrained(info["detector"])
            self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(info["detector"]).to(disp).eval()
            self.proc_sam = Sam2Processor.from_pretrained(info["segmentador"])
            self.sam = Sam2Model.from_pretrained(info["segmentador"]).to(disp).eval()
            self.partes = {"Grounding DINO (detector por texto)": self.dino, "SAM 2 (segmentador)": self.sam}
        else:
            from transformers import Sam3Model, Sam3Processor
            self.proc_sam = Sam3Processor.from_pretrained(info["segmentador"])
            self.sam = Sam3Model.from_pretrained(info["segmentador"], dtype=dtype).to(disp).eval()
            self.partes = {"SAM 3 (texto → máscaras)": self.sam}

    def ficha(self):
        return {k: f"{sum(p.numel() for p in m.parameters()) / 1e6:.0f} M parámetros (congelado)" for k, m in self.partes.items()}

    # ---- Grounded-SAM ----
    def _sam2(self, img, cajas):
        if not cajas:
            return np.zeros((0, img.size[1], img.size[0]), bool)
        ent = self.proc_sam(images=img, input_boxes=[[list(map(float, c)) for c in cajas]], return_tensors="pt").to(self.disp)
        sal = self.sam(**ent, multimask_output=False)
        m = self.proc_sam.post_process_masks(sal.pred_masks.cpu(), ent["original_sizes"].cpu())[0]
        m = m.numpy() if torch.is_tensor(m) else np.asarray(m)
        return m.reshape(len(cajas), -1, *m.shape[-2:])[:, 0].astype(bool)

    def _grounded(self, img, cfg):
        W, H = img.size
        frases = [cfg["frase_bolsa"], *cfg["frases_tapa"]] + ([cfg["frase_hongo"]] if cfg["buscar_hongos"] else [])
        ent = self.proc_dino(images=img, text=". ".join(frases) + ".", return_tensors="pt").to(self.disp)
        sal = self.dino(**ent)
        r = self.proc_dino.post_process_grounded_object_detection(sal, ent["input_ids"], threshold=cfg["umbral_dino"],
                                                                   text_threshold=cfg["umbral_texto_dino"], target_sizes=[(H, W)])[0]
        etiquetas = [str(e) for e in r.get("text_labels", r.get("labels", []))]
        cajas = r["boxes"].detach().cpu().numpy().reshape(-1, 4)
        punt = r["scores"].detach().cpu().numpy().reshape(-1)
        det = [dict(caja=c.tolist(), puntaje=float(s), etiqueta=e) for c, s, e in zip(cajas, punt, etiquetas)]
        es = lambda d, f: f.split()[-1] in d["etiqueta"]
        bolsas = [d for d in det if es(d, cfg["frase_bolsa"])]
        tapas = [d for d in det if any(es(d, f) for f in cfg["frases_tapa"]) and d not in bolsas]
        hongos = [d for d in det if cfg["buscar_hongos"] and es(d, cfg["frase_hongo"]) and d not in bolsas]
        mb, mt, mh = (self._sam2(img, [d["caja"] for d in l]) for l in (bolsas, tapas, hongos))
        return dict(detecciones=det, bolsas=[(m, d["puntaje"]) for m, d in zip(mb, bolsas)], tapas=list(mt), hongos=list(mh))

    # ---- SAM 3 ----
    def _sam3_frases(self, img, frases, cfg):
        """Todas las frases con UNA sola pasada por la parte visual (más rápido); si la versión no lo admite, una por una."""
        def resultado(salida, tam):
            r = self.proc_sam.post_process_instance_segmentation(salida, threshold=cfg["umbral_sam3"], mask_threshold=0.5, target_sizes=tam)[0]
            return [(m.cpu().numpy().astype(bool) if torch.is_tensor(m) else np.asarray(m, bool), float(s)) for m, s in zip(r["masks"], r["scores"])]
        try:
            ent = self.proc_sam(images=img, return_tensors="pt").to(self.disp)
            vis = self.sam.get_vision_features(pixel_values=ent["pixel_values"].to(self.dtype))
            tam = ent.get("original_sizes").tolist()
            return {f: resultado(self.sam(vision_embeds=vis, **self.proc_sam(text=[f], return_tensors="pt").to(self.disp)), tam) for f in frases}
        except Exception:
            salida = {}
            for f in frases:
                ent = self.proc_sam(images=img, text=f, return_tensors="pt").to(self.disp)
                ent["pixel_values"] = ent["pixel_values"].to(self.dtype)
                salida[f] = resultado(self.sam(**ent), ent.get("original_sizes").tolist())
            return salida

    def _sam3(self, img, cfg):
        W, H = img.size
        frases = [cfg["frase_bolsa"], *cfg["frases_tapa"]] + ([cfg["frase_hongo"]] if cfg["buscar_hongos"] else [])
        r = self._sam3_frases(img, frases, cfg)
        det = [dict(caja=_caja_de(m), puntaje=s, etiqueta=f) for f in frases for m, s in r[f]]
        return dict(detecciones=[d for d in det if d["caja"]], bolsas=r[cfg["frase_bolsa"]],
                    tapas=[m for f in cfg["frases_tapa"] for m, _ in r[f]], hongos=[m for m, _ in r.get(cfg["frase_hongo"], [])])

    @torch.no_grad()
    def detectar(self, img, cfg=None):
        """Devuelve TODAS las bolsas encontradas (sin duplicados ni cajas de grupo), la tapa y las setas reales."""
        cfg = dict(LIMPIEZA_POR_DEFECTO, **(cfg or {}))
        d = self._grounded(img, cfg) if self.cadena == "grounded_sam" else self._sam3(img, cfg)
        forma = img.size[::-1]
        union = lambda l: np.any(l, axis=0) if l else np.zeros(forma, bool)
        # una "tapa" que ocupa más del 35 % de la imagen es en realidad la bolsa entera: no se usa
        tapas = [m for m in d.pop("tapas") if m.mean() <= 0.35]
        # una "tapa" que coincide con una bolsa NO encerrada por otra es una bolsa (p. ej. "cap" marcando bolsas vecinas): no se usa.
        # Si esa bolsa SÍ está encerrada por otra (el papel visto desde arriba, rodeado por el anillo de la bolsa), sí es tapa.
        pq = lambda m: m[::8, ::8]
        bs = [pq(m) for m, _ in d["bolsas"] if m.mean() >= cfg["area_instancia_min"]]
        llenas = [envolvente(b) for b in bs]
        encerrada = lambda i: any(j != i and (llenas[j] & bs[i]).sum() > 0.8 * bs[i].sum() and llenas[j].sum() > 1.3 * bs[i].sum()
                                  for j in range(len(bs)))
        iou_ = lambda a_, b_: (a_ & b_).sum() / max((a_ | b_).sum(), 1)
        tapas = [t for t in tapas if not any(iou_(pq(t), b) > 0.6 and not encerrada(i) for i, b in enumerate(bs))]
        d["bolsas"] = instancias_unicas(d["bolsas"], cfg, union(tapas))
        mb = bolsa_principal(d["bolsas"], forma)
        if mb is not None:       # solo las piezas de tapa de tamaño razonable frente a la bolsa principal
            tapas = [m for m in tapas if (m & mb).sum() <= cfg["tapa_area_max"] * mb.sum()]
        d["mascara_tapa"] = union(tapas)
        d["mascara_hongo"] = hongos_reales(d.pop("hongos"), d["mascara_tapa"], mb, img.size[::-1], cfg)
        return d


def envolvente(m):
    """Envolvente convexa de una máscara: la bolsa vista desde arriba es un ANILLO alrededor de la tapa, y a veces
    el anillo queda abierto (la liga o una sombra lo cortan). Rellenar huecos no basta; la envolvente sí lo cierra."""
    pts = np.argwhere(m)
    if len(pts) < 3:
        return m.copy()
    casco = cv2.convexHull(pts[:, ::-1].astype(np.int32))
    out = np.zeros(m.shape, np.uint8)
    cv2.fillPoly(out, [casco], 1)
    return out.astype(bool) | m


def instancias_unicas(lista, cfg, tapa=None):
    """Deja una máscara por bolsa:
    1) quita las diminutas; 2) quita duplicadas (se solapan > 50 %);
    3) una máscara que contiene a 2 o más bolsas es un GRUPO → se quita;
    4) una máscara que contiene a UNA sola es la misma bolsa detectada dos veces → se queda solo la grande.
    La contención se mide con los huecos RELLENOS: vista desde arriba, la bolsa es un anillo alrededor de la tapa, y el papel
    que el detector confunde con "otra bolsa" queda dentro del anillo → se descarta como duplicada."""
    lista = sorted([(m, s) for m, s in lista if m.mean() >= cfg["area_instancia_min"]], key=lambda t: -t[1])
    peq = lambda m: m[::8, ::8]
    unicas = []
    for m, s in lista:
        pm = peq(m)
        if all((pm & peq(k)).sum() / max((pm | peq(k)).sum(), 1) <= cfg["iou_duplicado"] for k, _ in unicas):
            unicas.append((m, s))
    P_ = [envolvente(peq(m)) for m, _ in unicas]                       # cerradas: la bolsa vista desde arriba es un ANILLO alrededor de la tapa
    dentro = lambda a, b: (P_[a] & P_[b]).sum() / max(P_[b].sum(), 1) > cfg["contenida_min"]      # b está dentro de a
    hijos = {a: [b for b in range(len(unicas)) if b != a and dentro(a, b)] for a in range(len(unicas))}
    quitar = {a for a, h in hijos.items() if len(h) >= 2}                                          # grupos
    for a, h in hijos.items():
        if a not in quitar and len(h) == 1:
            quitar.add(h[0])                                                                        # anidada: misma bolsa
    return [t for k, t in enumerate(unicas) if k not in quitar]


def hongos_reales(lista_hongos, mascara_tapa, mb, forma, cfg):
    """De lo que el detector llama "mushroom" deja solo las SETAS formadas:
    - lo que cae sobre la tapa (papel, tela, liga) es la tapa → se descarta;
    - lo que está dentro de la bolsa y cubre más del 25 % de ella es el MICELIO blanco → se descarta."""
    if not lista_hongos:
        return np.zeros(forma, bool)
    tapa = ndimage.binary_dilation(mascara_tapa, iterations=5) if mascara_tapa.any() else mascara_tapa
    area_b = mb.sum() if mb is not None else np.prod(forma)
    buenas = []
    for m in lista_hongos:
        a = max(m.sum(), 1)
        if (m & tapa).sum() / a > cfg["hongo_sobre_tapa_max"]:
            continue
        if mb is not None and (m & mb).sum() / a > 0.8 and a > cfg["hongo_micelio_frac"] * area_b:
            continue
        buenas.append(m)
    return (np.any(buenas, axis=0) & ~tapa) if buenas else np.zeros(forma, bool)


def bolsa_principal(bolsas, forma):
    """La bolsa que se analiza: entre las que cubren el centro (medido con su envolvente, porque la tapa deja un hueco
    y a veces el anillo queda abierto), la MÁS GRANDE; si ninguna lo cubre, la más grande de todas.
    Se devuelve la máscara cerrada: la tapa que queda dentro se quita después con su propia regla."""
    if not bolsas:
        return None
    h, w = forma
    peq = [envolvente(m[::4, ::4]) for m, _ in bolsas]
    grandes = [cv2.resize(e.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) | ndimage.binary_fill_holes(m)
               for e, (m, _) in zip(peq, bolsas)]
    centro = [g for g in grandes if g[h // 2, w // 2]]
    return pieza_central(max(centro or grandes, key=lambda g: g.sum()))


def zona_verde(a):
    """Píxeles verdes y con color (posible moho Trichoderma): se protegen, nunca se borran."""
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 40)


def reglas_tapa(a, mt, mb, cfg):
    """¿Se puede quitar lo que el segmentador cree que es la tapa? Devuelve (sí/no, motivo, medidas)."""
    area = float(mt.sum() / max(mb.sum(), 1))
    medidas = dict(frac_tapa=area, frac_verde_protegido=float((mt & zona_verde(a)).sum() / max(mt.sum(), 1)) if mt.any() else 0.0)
    if area < cfg["tapa_area_min"]:
        return False, "no hay tapa (o es diminuta)", medidas
    if area > cfg["tapa_area_max"]:
        return False, f"demasiado grande ({area:.0%} de la bolsa): podría ser la bolsa", medidas
    verde = medidas["frac_verde_protegido"]
    return True, "tapa quitada" + (f" (se protegió un {verde:.0%} verde)" if verde > 0.01 else ""), medidas


def imagen_cruda(img, cfg=None):
    """«Sin ayuda»: la foto tal cual, solo reducida y puesta en un cuadrado gris."""
    cfg = dict(LIMPIEZA_POR_DEFECTO, **(cfg or {}))
    return cuadrar(reducir(img, cfg["lado_max"]), cfg["lado_salida"])


def limpiar_con_mascaras(img, mb, mt, cfg):
    """Quita el fondo (todo lo que no es la bolsa mb) y la tapa (mt, si pasa las reglas; lo verde se protege).
    Devuelve (imagen 384 que va al modelo, informe con cada paso)."""
    a = np.asarray(img)
    frac_bolsa = float(mb.mean()) if mb is not None else 0.0
    estado = "ok"
    if mb is None:
        estado, mb = "no encontró la bolsa: se deja el fondo", np.ones(a.shape[:2], bool)
    elif not (cfg["area_bolsa_min"] <= frac_bolsa <= cfg["area_bolsa_max"]):
        estado, mb = f"bolsa dudosa ({frac_bolsa:.0%} de la imagen): se deja el fondo", np.ones(a.shape[:2], bool)
    sin_fondo = a.copy()
    sin_fondo[~mb] = GRIS
    mt = mt & mb
    quitar, motivo, medidas = reglas_tapa(a, mt, mb, cfg)
    final = sin_fondo.copy()
    if quitar:
        borrar = ndimage.binary_dilation(mt, iterations=cfg["tapa_dilatar"]) & mb
        if cfg["proteger_verde"]:
            borrar &= ~zona_verde(a)
        final[borrar] = GRIS
    x0, y0, x1, y1 = [int(round(v)) for v in _caja_de(mb)]
    salida = cuadrar(PILImage.fromarray(final).crop((x0, y0, x1, y1)), cfg["lado_salida"])
    return salida, dict(estado=estado, frac_bolsa=frac_bolsa, tapa_quitada=quitar, motivo_tapa=motivo, **medidas,
                        mascara_bolsa=mb, mascara_tapa=mt, original=img, sin_fondo=PILImage.fromarray(sin_fondo),
                        sin_tapa=PILImage.fromarray(final))


def limpiar(img, segmentador, cfg=None):
    """Encuentra la bolsa principal, quita el fondo y la tapa. Además cuenta las bolsas grandes y mide las setas."""
    cfg = dict(LIMPIEZA_POR_DEFECTO, **(cfg or {}))
    img = reducir(img, cfg["lado_max"])
    det = segmentador.detectar(img, cfg)
    mb = bolsa_principal(det["bolsas"], img.size[::-1])
    salida, inf = limpiar_con_mascaras(img, mb, det["mascara_tapa"], cfg)
    area_p = mb.sum() if mb is not None else 1
    inf.update(detecciones=det["detecciones"], n_bolsas=int(sum(m.sum() >= cfg["bolsa_grande_frac"] * area_p for m, _ in det["bolsas"])),
               frac_hongos=float(det["mascara_hongo"].mean()), mascara_hongo=det["mascara_hongo"],
               caja_bolsa=_caja_de(mb) if mb is not None else None)
    return salida, inf


def analizar_foto(img, segmentador, clasificar, umbral, imagen="limpia", cfg=None, margen=0.05):
    """Foto con VARIAS bolsas: encuentra cada una, la prepara igual que en el entrenamiento y la clasifica.
    clasificar(lista de imágenes) -> probabilidades de contaminada. Devuelve la lista de bolsas y el conteo."""
    cfg = dict(LIMPIEZA_POR_DEFECTO, **(cfg or {}))
    img = reducir(img, cfg["lado_max"])
    det = segmentador.detectar(img, cfg)
    W, H = img.size
    entradas, cajas = [], []
    for m, s in det["bolsas"]:
        x0, y0, x1, y1 = _caja_de(m)
        mx, my = margen * (x1 - x0), margen * (y1 - y0)
        c = (int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, x1 + mx)), int(min(H, y1 + my)))
        if imagen == "limpia":
            sub = lambda q: q[c[1]:c[3], c[0]:c[2]]
            e, _ = limpiar_con_mascaras(img.crop(c), pieza_central(sub(m)), sub(det["mascara_tapa"]), cfg)
        else:
            e = cuadrar(img.crop(c), cfg["lado_salida"])
        entradas.append(e); cajas.append([x0, y0, x1, y1])
    probs = list(clasificar(entradas)) if entradas else []
    bolsas = [dict(caja=c, prob_contaminada=float(p), clase="contaminada" if p >= umbral else "sana", imagen_modelo=e)
              for c, p, e in zip(cajas, probs, entradas)]
    conteo = dict(bolsas=len(bolsas), contaminadas=sum(b["clase"] == "contaminada" for b in bolsas),
                  sanas=sum(b["clase"] == "sana" for b in bolsas), frac_hongos=float(det["mascara_hongo"].mean()))
    return dict(bolsas=bolsas, conteo=conteo, foto=img)


# ---------------- clasificador zero-shot ----------------
def _vector(o):
    return o if torch.is_tensor(o) else (o.pooler_output if getattr(o, "pooler_output", None) is not None else o[0])


class ModeloZS:
    """Un modelo imagen-texto (CLIP o SigLIP 2) usado SIN entrenar: compara la imagen con frases."""

    def __init__(self, clave, disp="cpu", dtype=torch.float32):
        from transformers import AutoModel, AutoProcessor
        self.clave, self.info, self.disp, self.dtype = clave, MODELOS_ZS[clave], disp, dtype
        self.modelo = AutoModel.from_pretrained(self.info["id"], dtype=dtype).to(disp).eval()
        self.proc = AutoProcessor.from_pretrained(self.info["id"])

    def ficha(self):
        m, cfgv, cfgt = self.modelo, self.modelo.config.vision_config, self.modelo.config.text_config
        vis = getattr(m, "vision_model", None)
        txt = getattr(m, "text_model", None)
        ip = self.proc.image_processor
        tam = getattr(ip, "crop_size", None) or getattr(ip, "size", None)
        return {
            "Modelo": self.info["nombre"], "Repositorio": self.info["id"],
            "Parámetros totales": f"{sum(p.numel() for p in m.parameters()) / 1e6:.0f} M (todos congelados: zero-shot no entrena)",
            "Codificador de imagen": f"ViT · {cfgv.num_hidden_layers} capas · ancho {cfgv.hidden_size} · parches de {cfgv.patch_size} px · "
                                     f"{sum(p.numel() for p in vis.parameters()) / 1e6:.0f} M" if vis is not None else "-",
            "Codificador de texto": f"Transformer · {cfgt.num_hidden_layers} capas · ancho {cfgt.hidden_size} · "
                                    f"{sum(p.numel() for p in txt.parameters()) / 1e6:.0f} M" if txt is not None else "-",
            "Entrada de imagen": f"{tam} · media {list(np.round(ip.image_mean, 3))} · desviación {list(np.round(ip.image_std, 3))}",
            "Escala (temperatura)": f"{self.escala():.1f}" + (f" · sesgo {float(m.logit_bias):.2f}" if hasattr(m, "logit_bias") else ""),
            "Cómo decide": "softmax entre la similitud con las frases «sana» y «contaminada» (CLIP y SigLIP igual, para comparar)",
        }

    def escala(self):
        return float(self.modelo.logit_scale.detach().float().exp())

    def entradas(self, imgs):
        ent = self.proc(images=imgs, return_tensors="pt")
        kw = {k: v.to(self.disp) for k, v in ent.items() if torch.is_tensor(v)}
        kw["pixel_values"] = kw["pixel_values"].to(self.dtype)
        return kw

    def lo_que_ve(self, img):
        """La imagen EXACTA que entra a la red (después de reescalar y normalizar), devuelta a colores visibles."""
        ip = self.proc.image_processor
        x = self.entradas([img])["pixel_values"][0].float().cpu().numpy().transpose(1, 2, 0)
        x = x * np.array(ip.image_std) + np.array(ip.image_mean)
        return np.clip(x, 0, 1)

    @torch.no_grad()
    def emb_imagenes(self, imgs):
        v = _vector(self.modelo.get_image_features(**self.entradas(imgs)))
        return F.normalize(v.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def emb_textos(self, frases):
        kw = dict(padding="max_length", max_length=64) if self.info["familia"] == "siglip" else dict(padding=True)
        t = self.proc(text=list(frases), return_tensors="pt", truncation=True, **kw)
        t = {k: v.to(self.disp) for k, v in t.items() if torch.is_tensor(v)}
        v = _vector(self.modelo.get_text_features(**t))
        return F.normalize(v.float(), dim=-1).cpu().numpy()


def vector_clase(E_frases):
    v = np.asarray(E_frases, np.float32).mean(0)
    return v / np.linalg.norm(v)


def prob_contaminada(E_img, t_sana, t_cont, escala):
    """Probabilidad de 'contaminada' = softmax(escala · [similitud con «sana», similitud con «contaminada»])."""
    s = escala * np.stack([E_img @ t_sana, E_img @ t_cont], 1)
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e[:, 1] / e.sum(1)


def mapa_oclusion(modelo, img, t_sana, t_cont, rejilla=7, lado=224):
    """¿Dónde mira? Se tapa con gris cada casilla de una rejilla y se mide cuánto cambia la probabilidad.
    Positivo (rojo): esa zona empuja hacia 'contaminada'. Negativo (azul): empuja hacia 'sana'."""
    base = cuadrar(img, lado)
    a = np.asarray(base)
    paso = lado // rejilla
    variantes = []
    for i in range(rejilla):
        for j in range(rejilla):
            b = a.copy()
            b[i * paso:(i + 1) * paso, j * paso:(j + 1) * paso] = GRIS
            variantes.append(PILImage.fromarray(b))
    E = modelo.emb_imagenes([base] + variantes)
    p = prob_contaminada(E, t_sana, t_cont, modelo.escala())
    return p[0], (p[0] - p[1:]).reshape(rejilla, rejilla)


# ---------------- redes neuronales entrenables: MISMA arquitectura para todas ----------------
# base preentrenada -> mapa de rasgos por zona -> promedio global -> Dropout -> 1 neurona (sigmoide)
MEDIA_IN, DESV_IN = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
REDES = {
    "dinov2_small":   dict(tipo="vit", nombre="DINOv2-S/14", hf="facebook/dinov2-small", media=MEDIA_IN, desv=DESV_IN, lado=224,
                           preentrenamiento="LVD-142M: 142 M de fotos SIN etiquetas (autosupervisado, alumno-maestro)"),
    "siglip2_base":   dict(tipo="vit", nombre="SigLIP 2 B/16", hf="google/siglip2-base-patch16-224", media=[0.5] * 3, desv=[0.5] * 3, lado=224,
                           preentrenamiento="WebLI: miles de millones de pares imagen-texto (pérdida sigmoide)"),
    "siglip2_so400m": dict(tipo="vit", nombre="SigLIP 2 So400m/14", hf="google/siglip2-so400m-patch14-384", media=[0.5] * 3, desv=[0.5] * 3, lado=384,
                           preentrenamiento="WebLI: miles de millones de pares imagen-texto (pérdida sigmoide)"),
    "convnext_tiny":  dict(tipo="cnn", nombre="ConvNeXt-Tiny", hf=None, media=MEDIA_IN, desv=DESV_IN, lado=224,
                           preentrenamiento="ImageNet-1k: 1,28 M de fotos CON etiqueta (1000 clases)"),
}
FRACCION_DESCONGELAR = 1 / 6      # al afinar se descongela el último sexto de los bloques de CUALQUIER red


def preparar_red(img, red):
    """Lo que entra a la red: la imagen limpia reescalada al tamaño de la red y normalizada con su media y desviación."""
    info = REDES[red]
    a = np.asarray(img.convert("RGB").resize((info["lado"], info["lado"]), PILImage.BILINEAR), np.float32) / 255
    return ((a - np.array(info["media"], np.float32)) / np.array(info["desv"], np.float32)).transpose(2, 0, 1).astype(np.float32)


def crear_red(red, dropout=0.6):
    nn = torch.nn

    class RedBolsas(nn.Module):
        """Misma arquitectura para todas: base -> promedio global de su mapa de rasgos -> Dropout -> Linear(1)."""

        def __init__(self):
            super().__init__()
            self.red, self.tipo = red, REDES[red]["tipo"]
            if self.tipo == "cnn":
                import torchvision
                m = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1")
                self.base = m.features
                self.bloques = [b for etapa in self.base for b in (etapa if isinstance(etapa, nn.Sequential) else [])
                                if type(b).__name__ == "CNBlock"]
                self.dim, self.norma_final = 768, None
            else:
                from transformers import AutoModel
                m = AutoModel.from_pretrained(REDES[red]["hf"])
                if red.startswith("siglip"):
                    self.base = m.vision_model
                    self.bloques = list(self.base.encoder.layers)
                    self.norma_final = self.base.post_layernorm
                    self.dim = m.config.vision_config.hidden_size
                else:
                    self.base = m
                    self.bloques = list(self.base.encoder.layer)
                    self.norma_final = self.base.layernorm
                    self.dim = m.config.hidden_size
            self.drop = nn.Dropout(dropout)
            self.cabeza = nn.Linear(self.dim, 1)

        def mapa(self, x):
            """Rasgos por zona (B × zonas × dim) y el lado de la cuadrícula de zonas."""
            if self.tipo == "cnn":
                f = self.base(x)
                return f.flatten(2).transpose(1, 2), f.shape[-1]
            h = self.base(pixel_values=x).last_hidden_state
            if self.red.startswith("dinov2"):
                h = h[:, 1:]                                   # sin el vector CLS: solo los parches
            return h, int(np.sqrt(int(h.shape[1])) + 0.5)

        def rasgos(self, x):
            return self.mapa(x)[0].mean(1)                     # promedio global: igual para todas las redes

        def forward(self, x):
            return self.cabeza(self.drop(self.rasgos(x))).squeeze(1)

        def congelar_base(self):
            for p in self.base.parameters():
                p.requires_grad = False

        def descongelar_final(self):
            n = max(1, int(np.ceil(len(self.bloques) * FRACCION_DESCONGELAR)))
            for b in self.bloques[-n:]:
                for p in b.parameters():
                    p.requires_grad = True
            if self.norma_final is not None:
                for p in self.norma_final.parameters():
                    p.requires_grad = True
            return n

        def pesos_entrenables(self):
            return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    return RedBolsas()


def ficha_red(m, n_descongelar=None):
    """Arquitectura y parámetros de una red, para compararlas lado a lado."""
    total = sum(p.numel() for p in m.parameters())
    base = sum(p.numel() for p in m.base.parameters())
    cabeza = sum(p.numel() for p in m.cabeza.parameters())
    n = n_descongelar or max(1, int(np.ceil(len(m.bloques) * FRACCION_DESCONGELAR)))
    final = sum(p.numel() for b in m.bloques[-n:] for p in b.parameters()) + \
        (sum(p.numel() for p in m.norma_final.parameters()) if m.norma_final is not None else 0)
    return {"red": REDES[m.red]["nombre"], "tipo": "Transformer (ViT)" if m.tipo == "vit" else "CNN (convolucional)",
            "preentrenamiento": REDES[m.red]["preentrenamiento"], "entrada": f"{REDES[m.red]['lado']}×{REDES[m.red]['lado']} px",
            "bloques": len(m.bloques), "ancho (rasgos)": m.dim, "parámetros totales": total, "parámetros base": base,
            "cabeza (sonda lineal)": cabeza, "afinado (cabeza + último sexto)": cabeza + final, "bloques descongelados al afinar": n}


def cargar_red(red, pesos, disp, dropout=0.6):
    """La base se descarga preentrenada y encima se cargan SOLO los pesos entrenados (cabeza + parte final)."""
    m = crear_red(red, dropout)
    falt = m.load_state_dict(pesos if isinstance(pesos, dict) else torch.load(pesos, map_location="cpu"), strict=False)
    assert not falt.unexpected_keys, falt.unexpected_keys
    return m.to(disp).eval()


class ClasificadorFinal:
    """Lo que se conecta en la aplicación de escritorio:
    foto → limpieza (fondo y tapa) → red ganadora → % contaminada → sana / contaminada.
    Sirve para el ganador sea zero-shot (CLIP / SigLIP 2) o una red entrenada (ensamble de los modelos de cada partición)."""

    def __init__(self, carpeta, disp=None):
        self.carpeta = carpeta
        self.cfg = json.load(open(os.path.join(carpeta, "config.json"), encoding="utf-8"))
        self.disp = disp or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.disp == "cuda" else torch.float32
        self.segmentador = Segmentador(self.cfg["cadena_limpieza"], self.disp, dtype)
        if self.cfg["tipo"] == "zero_shot":
            self.modelo = ModeloZS(self.cfg["modelo"], self.disp, dtype)
            T = np.load(os.path.join(carpeta, "texto_clases.npy"))
            self.t_sana, self.t_cont = T[0], T[1]
        else:
            self.redes = [cargar_red(self.cfg["red"], os.path.join(carpeta, f), self.disp) for f in self.cfg["pesos"]]

    @torch.no_grad()
    def probs(self, imagenes):
        if self.cfg["tipo"] == "zero_shot":
            return prob_contaminada(self.modelo.emb_imagenes(imagenes), self.t_sana, self.t_cont, self.modelo.escala())
        x = torch.from_numpy(np.stack([preparar_red(i, self.cfg["red"]) for i in imagenes])).to(self.disp)
        return np.mean([torch.sigmoid(m(x).float()).cpu().numpy() for m in self.redes], axis=0)

    def predecir(self, img):
        """Foto con UNA bolsa en primer plano."""
        entrada, informe = limpiar(img, self.segmentador, self.cfg["limpieza"])
        p = float(self.probs([entrada])[0])
        return dict(prob_contaminada=p, clase="contaminada" if p >= self.cfg["umbral"] else "sana", umbral=self.cfg["umbral"],
                    estado_limpieza=informe["estado"], setas_detectadas=informe["frac_hongos"], imagen_modelo=entrada)

    def analizar_foto(self, img):
        """Foto con VARIAS bolsas: cuántas hay, cuántas sanas y cuántas contaminadas (cada una con su %)."""
        return analizar_foto(img, self.segmentador, self.probs, self.cfg["umbral"], "limpia", self.cfg["limpieza"])
