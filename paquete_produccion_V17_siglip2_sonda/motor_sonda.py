# motor_sonda.py · Proyecto Setas V17 · sonda lineal de SigLIP 2 So400m
# foto -> limpieza (motor_v17, sin cambios) -> SigLIP 2 So400m congelada (una sola copia) -> 5 cabezas lineales -> promedio
import json, os
import numpy as np
import torch
from motor_v17 import Segmentador, crear_red, preparar_red, limpiar, analizar_foto


class ClasificadorSonda:
    def __init__(self, carpeta, disp=None):
        self.carpeta = carpeta
        self.cfg = json.load(open(os.path.join(carpeta, "config.json"), encoding="utf-8"))
        self.disp = disp or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.disp == "cuda" else torch.float32
        self.segmentador = Segmentador(self.cfg["cadena_limpieza"], self.disp, dtype)
        self.red = crear_red(self.cfg["red"]).to(self.disp).eval()      # base preentrenada; su cabeza propia no se usa
        W, b = [], []
        for f in self.cfg["cabezas"]:
            d = torch.load(os.path.join(carpeta, f), map_location="cpu")
            W.append(d["cabeza.weight"].float().reshape(-1))
            b.append(d["cabeza.bias"].float().reshape(-1)[0])
        self.W = torch.stack(W).to(self.disp)     # cabezas x 1152
        self.b = torch.stack(b).to(self.disp)     # cabezas

    @torch.no_grad()
    def rasgos(self, imagenes, lote=8):
        out = []
        for i in range(0, len(imagenes), lote):
            x = torch.from_numpy(np.stack([preparar_red(im, self.cfg["red"]) for im in imagenes[i:i + lote]])).to(self.disp)
            with torch.autocast(self.disp, enabled=self.disp == "cuda"):   # igual que al entrenar las cabezas
                out.append(self.red.rasgos(x).float())
        return torch.cat(out)

    @torch.no_grad()
    def probs(self, imagenes):
        # imagenes: bolsas YA limpias (PIL). Devuelve el % de contaminada (promedio de las 5 cabezas).
        X = self.rasgos(imagenes)
        return torch.sigmoid(X @ self.W.T + self.b).mean(1).cpu().numpy()

    def predecir(self, img):
        # Foto con UNA bolsa en primer plano.
        entrada, informe = limpiar(img, self.segmentador, self.cfg["limpieza"])
        p = float(self.probs([entrada])[0])
        return dict(prob_contaminada=p, clase="contaminada" if p >= self.cfg["umbral"] else "sana", umbral=self.cfg["umbral"],
                    estado_limpieza=informe["estado"], setas_detectadas=informe["frac_hongos"], imagen_modelo=entrada)

    def analizar_foto(self, img):
        # Foto con VARIAS bolsas: conteo de sanas y contaminadas (cada una con su %).
        return analizar_foto(img, self.segmentador, self.probs, self.cfg["umbral"], "limpia", self.cfg["limpieza"])
