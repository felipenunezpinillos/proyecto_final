# Clasificador de bolsas de orellana · V17 · SigLIP 2 So400m (sonda lineal)

**Modelo:** SigLIP 2 So400m · sonda lineal. Red base SigLIP 2 So400m congelada (se descarga de Hugging Face: `google/siglip2-so400m-patch14-384`)
+ 5 cabezas lineales entrenadas en la V17 (una por partición), promediadas.

**Por qué este y no ConvNeXt (ganador por reglas):** en la otra finca obtuvo AUC 0.917
contra 0.801 de ConvNeXt, con especificidad 0.88
contra 0.42. **Se eligió después de ver esa prueba**: su AUC allí es optimista.

- Limpieza: la misma de la V17 (grounded_sam): encuentra la bolsa, quita fondo y tapa, protege lo verde.
- Umbral: 0.603 → `prob_contaminada >= umbral` = contaminada.
- Roboflow (prueba por partición): AUC 0.778 · recall 0.76.
- Otra finca: AUC 0.917 · recall 0.78 · especificidad 0.88.

## Uso
```python
from motor_sonda import ClasificadorSonda
clf = ClasificadorSonda("ruta/al/paquete")      # disp="cpu" o "cuda"; por defecto usa GPU si hay
clf.predecir(img)        # una bolsa: clase, % contaminada, umbral, estado de la limpieza, imagen que vio la red
clf.analizar_foto(img)   # varias bolsas, con conteo
```

## Antes de usarlo en una finca
1. Medir el tiempo por foto en el computador del cliente: `python medir_velocidad.py carpeta_fotos cpu`.
2. Etiquetar un lote de fotos de esa finca (idealmente 50 sanas y 50 contaminadas, de varios días) y medir AUC, recall y especificidad.
3. Ajustar el umbral con ese lote según el costo de cada error: si escaparse una contaminada cuesta más que revisar una sana, bajarlo.
4. Tomar las fotos siempre igual (mismo ángulo y distancia): el modelo se entrenó con fotos desde arriba, sobre una mesa.

Requisitos: ver `requirements.txt`. Memoria: la red base pesa ~1,7 GB en float32 (al cargarla se lee también el codificador de
texto, que luego se libera). En CPU la limpieza (Grounding DINO + SAM 2) es la parte más lenta.
