# Revisión de bolsas de orellana · aplicación

Aplicación local para revisar fotos de bolsas de orellana y marcar las que pueden estar contaminadas.
Corre en el propio computador y se abre en el navegador (`http://127.0.0.1:8765`). **Las fotos no salen del equipo.**

Usa el paquete de producción de la V17 que está en `modelo/`:
**limpieza con Grounded-SAM** (`motor_v17.py`, el mismo archivo que se evaluó) + **sonda lineal sobre SigLIP 2 So400m**
(`motor_sonda.py`, 5 cabezas promediadas, umbral 0,603).

## Cómo abrirla

| Sistema | Qué hacer |
|---|---|
| Windows | Doble clic en `Abrir_en_Windows.bat` |
| Mac | Doble clic en `Abrir_en_Mac_o_Linux.command` (la primera vez: clic derecho → Abrir) |
| Linux | `bash Abrir_en_Mac_o_Linux.command` |

- Requiere **Python 3.10 a 3.12** (python.org; en Windows marque «Add Python to PATH»).
- **La primera vez** instala las librerías (~1–2 GB, sobre todo PyTorch) y descarga los modelos de Hugging Face (~5 GB: SigLIP 2 4,3 GB + Grounding DINO 0,7 GB + SAM 2.1 0,2 GB). Necesita internet y tarda varios minutos.
- Después abre sin internet. No cierre la ventana negra mientras use la aplicación
  (si se cierra, la página lo avisa: «Programa cerrado»; basta volver a abrir el lanzador).
- Si el lanzador se abre dos veces, la segunda solo abre el navegador en la app que ya corre.
  Si el puerto 8765 lo usa otro programa, la app toma el siguiente libre y lo dice en la ventana negra.
- Acepta JPG, PNG, WebP y también HEIC de iPhone. Fotos grandes de celular no son problema: el sistema las reduce
  a 1024 px de lado antes de analizarlas (lo hace el motor, igual que en la evaluación).
- Manual, sin los lanzadores: `pip install -r requirements.txt` y luego `python app.py`.

### Publicarla en internet (URL pública con ngrok)

```
bash Publicar_en_internet.sh
```

Enciende la app, abre un túnel de ngrok y muestra la URL pública (https). El análisis sigue corriendo en **este**
computador: la URL funciona solo mientras esa ventana esté abierta (Ctrl + C la apaga).
Requiere ngrok instalado y con la cuenta configurada (`ngrok config add-authtoken ...`). Con la cuenta gratuita:

- La URL es siempre la misma (el dominio gratuito de la cuenta, `*.ngrok-free.dev`).
- La primera vez, cada visitante ve una página de aviso de ngrok y debe pulsar «Visit Site».
- Cualquiera con el enlace puede usar la app. Para pedir clave: `SETAS_CLAVE=algo bash Publicar_en_internet.sh`
  (usuario `setas`).
- Si dos personas suben fotos a la vez, el sistema las atiende por turnos; si la espera pasa de 90 s, pide intentar
  de nuevo en un minuto.
- Desde internet la página cambia el aviso de privacidad: las fotos viajan al computador que hace el análisis y no se
  guardan (la app nunca las escribe en disco). En el celular, el recuadro dice «Toque aquí para tomar o elegir las fotos».

Opciones: `python app.py --cpu` (forzar CPU) · `--no-abrir` (no abrir el navegador) ·
`--sin-modelo` (**solo para revisar la interfaz**: resultados inventados, con un aviso rojo en pantalla).

## Qué hace

- **Revisar bolsas:** una foto por bolsa. Se pueden subir muchas a la vez y quedan **ordenadas de mayor a menor riesgo** (triaje).
  Cada bolsa sale con un semáforo, qué hacer, una barra de riesgo, la imagen que miró el modelo (sin fondo ni tapa) y avisos cuando la foto no sirve.
  Se puede descargar un resumen en CSV que abre en Excel.
- **Foto con varias bolsas:** encuentra las bolsas, las numera sobre la foto y dice cuáles revisar primero.
- **Cómo usar:** cómo tomar la foto, cómo leer el resultado y las limitaciones. La app se puede usar sin otra documentación.

### El semáforo

| Puntaje del modelo `p` (umbral `u` = 0,603, margen `m` = 0,10) | Se muestra |
|---|---|
| `p ≥ u + m` | **Contaminada**: sepárela y revísela |
| `u − m ≤ p < u + m` | **Dudosa**: revísela a mano |
| `p < u − m` | **Sana** |
| la limpieza no encontró ninguna bolsa | **Repita la foto** (no se muestra semáforo; el puntaje queda en «Detalles técnicos») |

La decisión binaria del modelo (`p ≥ u`) es la misma con que se midió el desempeño y aparece en «Detalles técnicos».
La zona «Dudosa» es una decisión de diseño de la interfaz: como el puntaje **no está calibrado**, no se muestra como porcentaje.
**El margen de 0,10 no se validó**: solo envía a revisión manual las bolsas cercanas al umbral.

`ajustes_app.json` permite cambiar el umbral y el margen sin tocar código. El umbral solo debe cambiarse después de validar con fotos etiquetadas de la finca cliente.

## Antes de la demo (checklist)

1. Abrir la app **una vez con internet** el día anterior, para que descargue todo.
2. Medir la velocidad en el computador de la demo: `cd modelo` y `python medir_velocidad.py carpeta_con_fotos cpu`.
   En CPU, la limpieza (Grounding DINO + SAM 2) es la parte lenta: planear la demo con 3–5 fotos, no 50.
   Medido el 29-nov-2026 en un portátil Intel i7-1355U sin GPU (8 fotos de celular de la otra finca):
   **21 s por foto** en promedio (17–27 s), de los cuales SigLIP 2 + cabezas son 3,9 s.
   Por etapas: Grounding DINO ≈ 52 %, SAM 2 ≈ 28 %, SigLIP 2 ≈ 18 %. Cargar los modelos ya descargados: 3–7 s.
   Mientras analiza, la app muestra los segundos transcurridos y, desde la segunda foto, cuánto falta.
3. Tener a mano: 2–3 fotos de bolsas **sanas** y 2–3 **contaminadas**. Lo ideal es usar fotos de prueba que el modelo no vio:
   del paquete de la otra finca o de partición de prueba. Agregar una foto con varias bolsas grandes y una foto «mala»
   (sin bolsa o muy lejana) para mostrar los avisos.
4. No dejar la app en `--sin-modelo` durante la demo.

## Estructura

```
app.py                     servidor local (Flask) y puente con el modelo
interfaz/                  index.html, estilos.css, app.js (sin librerías externas: funciona sin internet)
modelo/                    paquete de producción V17 · SigLIP 2 sonda (sin cambios)
ajustes_app.json           umbral y margen de la zona «Dudosa»
requirements.txt
Abrir_en_Windows.bat / Abrir_en_Mac_o_Linux.command
```
