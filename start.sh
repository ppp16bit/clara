#!/bin/bash

set -e

msg="starting the ollama engine. . ."
art='⠀⠀⣀⣀⠀⠀⠀⠀⠀⣀⣀⠀⠀
⠀⢰⡏⢹⡆⠀⠀⠀⢰⡏⢹⡆⠀
⠀⢸⡇⣸⡷⠟⠛⠻⢾⣇⣸⡇⠀
⢠⡾⠛⠉⠁⠀⠀⠀⠈⠉⠛⢷⡄
⣿⠀⢀⣄⢀⣠⣤⣄⡀⣠⡀⠀⣿
⢻⣄⠘⠋⡞⠉⢤⠉⢳⠙⠃⢠⡿
⣼⠃⠀⠀⠳⠤⠬⠤⠞⠀⠀⠘⣷
⢿⡄⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⡿
⢸⡟⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⡇
⢸⡅⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⡿'

msg_len=${#msg}
firstline=$(echo "$art" | head -n1)
echo "$msg $firstline"
echo "$art" | tail -n +2 | while read -r line; do
  printf "%${msg_len}s %s\n" "" "$line"
done

echo "waiting for ollama. . ."
while ! curl -s "$OLLAMA_HOST" > /dev/null; do
  sleep 1
done
echo "ollama is up! :>"
exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}"