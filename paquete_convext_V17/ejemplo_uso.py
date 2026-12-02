from PIL import Image
from motor_v17 import ClasificadorFinal

clf = ClasificadorFinal(".")                    # la primera vez descarga de Hugging Face la red base y el segmentador

r = clf.predecir(Image.open("mi_bolsa.jpg"))    # una bolsa en primer plano
print(r["clase"], f"{r['prob_contaminada']:.0%}", r["estado_limpieza"])

a = clf.analizar_foto(Image.open("estante.jpg"))  # varias bolsas
print(a["conteo"])                              # {'bolsas': 12, 'contaminadas': 3, 'sanas': 9, ...}
