# Clasificador de bolsas de orellana · V17

**Ganador:** ConvNeXt-Tiny · afinada (EXPERIMENTAL) · diagnóstico: INESTABLE
- Limpieza: Grounded-SAM (Grounding DINO + SAM 2) (encuentra la bolsa, quita fondo y tapa, protege lo verde).
- Umbral: 0.547 → `prob_contaminada >= umbral` = contaminada.
- Roboflow (test por partición): AUC 0.854 · precisión 0.65 · recall 0.86 · F1 0.74.
- Producción (Hugging Face): AUC 0.801.

## Uso
- `ClasificadorFinal(carpeta).predecir(img)`: una bolsa.
- `.analizar_foto(img)`: varias bolsas, con conteo.

Pensado para escritorio. Con GPU NVIDIA, menos de 1 s por foto; solo con CPU, varios segundos (la limpieza es lo más pesado).
En una finca nueva, el AUC se mantiene mejor que el umbral: conviene recalibrar el umbral con unas pocas fotos etiquetadas del lugar.
