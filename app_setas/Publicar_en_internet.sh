#!/bin/bash
# Publica la app en una URL pública (https) con ngrok.
# El análisis sigue corriendo en ESTE computador: la URL funciona solo mientras esta ventana esté abierta.
# Uso:   bash Publicar_en_internet.sh
# Opcional:  NGROK_URL=mi-dominio.ngrok-free.app bash Publicar_en_internet.sh   (fijar el dominio de su cuenta)
#            SETAS_CLAVE=algo bash Publicar_en_internet.sh                       (pedir usuario "setas" y esa clave)
cd "$(dirname "$0")"
PUERTO="${SETAS_PUERTO:-8765}"
LOG="$(mktemp -t setas_app.XXXX)"

command -v ngrok >/dev/null || { echo "Falta ngrok. Instálelo desde https://ngrok.com/download y ejecute 'ngrok config add-authtoken ...'"; exit 1; }
[ -x .venv/bin/python ] || { echo "Primero abra la app una vez con Abrir_en_Mac_o_Linux.command (instala lo necesario)."; exit 1; }

limpiar() { [ -n "$NGROK" ] && kill "$NGROK" 2>/dev/null; [ -n "$APP" ] && kill "$APP" 2>/dev/null; rm -f "$LOG"; }
trap limpiar EXIT
trap 'exit 0' INT TERM

if curl -s "127.0.0.1:$PUERTO/api/estado" | grep -q '"estado"'; then
  echo "La app ya está corriendo en el puerto $PUERTO: se publica esa."
else
  echo "Encendiendo la app..."
  .venv/bin/python app.py --no-abrir > "$LOG" 2>&1 &
  APP=$!
  until grep -q "Abra en el navegador" "$LOG"; do
    kill -0 "$APP" 2>/dev/null || { cat "$LOG"; echo "La app no arrancó."; exit 1; }
    sleep 0.5
  done
  PUERTO="$(grep -o '127.0.0.1:[0-9]*' "$LOG" | head -1 | cut -d: -f2)"
fi

echo "Cargando el modelo (unos segundos si ya está descargado)..."
until curl -s "127.0.0.1:$PUERTO/api/estado" | grep -q '"listo"'; do
  if curl -s "127.0.0.1:$PUERTO/api/estado" | grep -q '"error"'; then
    curl -s "127.0.0.1:$PUERTO/api/estado"; echo; echo "El modelo no cargó."; exit 1
  fi
  sleep 1
done

ARGS=(http "$PUERTO" --log=stdout --log-level=warn)
[ -n "$NGROK_URL" ] && ARGS+=(--url="$NGROK_URL")
[ -n "$SETAS_CLAVE" ] && ARGS+=(--basic-auth="setas:$SETAS_CLAVE")
ngrok "${ARGS[@]}" > /dev/null &
NGROK=$!

URL=""
for _ in $(seq 1 30); do
  URL="$(curl -s 127.0.0.1:4040/api/tunnels | grep -o '"public_url":"https://[^"]*' | head -1 | cut -d'"' -f4)"
  [ -n "$URL" ] && break
  kill -0 "$NGROK" 2>/dev/null || { echo "ngrok no arrancó. Pruebe 'ngrok http $PUERTO' para ver el error."; exit 1; }
  sleep 1
done
[ -n "$URL" ] || { echo "No se obtuvo la URL de ngrok."; exit 1; }

echo
echo "======================================================================"
echo " Revisión de bolsas de orellana · publicada en internet"
echo
echo "   $URL"
echo
[ -n "$SETAS_CLAVE" ] && echo " Usuario: setas · Clave: la que puso en SETAS_CLAVE" && echo
echo " La primera vez, ngrok muestra una página de aviso: pulse «Visit Site»."
echo " Funciona mientras esta ventana esté abierta. Para apagar: Ctrl + C"
echo "======================================================================"
wait "$NGROK"
