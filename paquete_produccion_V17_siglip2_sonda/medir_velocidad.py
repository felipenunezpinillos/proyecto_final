# Uso: python medir_velocidad.py carpeta_con_fotos [cpu|cuda]
# Mide el tiempo por foto EN ESTE COMPUTADOR (limpieza + clasificación y solo clasificación).
import sys, os, time, glob
from PIL import Image
from motor_sonda import ClasificadorSonda

carpeta = sys.argv[1] if len(sys.argv) > 1 else "."
disp = sys.argv[2] if len(sys.argv) > 2 else None
fotos = sorted(glob.glob(os.path.join(carpeta, "*.jp*g")) + glob.glob(os.path.join(carpeta, "*.png")))[:10]
assert fotos, "No hay fotos .jpg/.png en la carpeta"
t0 = time.perf_counter(); clf = ClasificadorSonda(".", disp); t_carga = time.perf_counter() - t0
print(f"Dispositivo: {clf.disp} · carga de modelos: {t_carga:.1f} s")
clf.predecir(Image.open(fotos[0]).convert("RGB"))          # calentamiento
t_tot, t_cls = [], []
for f in fotos:
    img = Image.open(f).convert("RGB")
    t0 = time.perf_counter(); r = clf.predecir(img); t_tot.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); clf.probs([r["imagen_modelo"]]); t_cls.append(time.perf_counter() - t0)
    print(f"  {os.path.basename(f)}: {r['clase']:<11} {r['prob_contaminada']:.0%} · total {t_tot[-1]:.2f} s · solo red {t_cls[-1]:.2f} s")
print(f"PROMEDIO: total {sum(t_tot)/len(t_tot):.2f} s por foto · solo la red {sum(t_cls)/len(t_cls):.2f} s")
