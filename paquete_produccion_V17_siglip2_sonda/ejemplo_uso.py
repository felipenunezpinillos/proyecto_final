from PIL import Image
from motor_sonda import ClasificadorSonda

clf = ClasificadorSonda(".")                     # la primera vez descarga de Hugging Face SigLIP 2 y el segmentador

r = clf.predecir(Image.open("mi_bolsa.jpg"))     # una bolsa en primer plano
print(r["clase"], f"{r['prob_contaminada']:.0%}", "umbral", r["umbral"], r["estado_limpieza"])

a = clf.analizar_foto(Image.open("estante.jpg"))  # varias bolsas
print(a["conteo"])
