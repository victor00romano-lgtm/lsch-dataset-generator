#!/usr/bin/env bash
# Baixa o ONNX Runtime (uma vez) e compila. Linux ou WSL.
# Antes: sudo apt install build-essential cmake curl libopencv-dev libopencv-contrib-dev fonts-dejavu-core
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
version=1.20.1
case "$(uname -m)" in
  x86_64) arch=x64 ;;
  aarch64) arch=aarch64 ;;
  *) echo "arquitetura nao suportada: $(uname -m)" >&2; exit 1 ;;
esac
# fora da pasta do projeto, para o OneDrive nao sincronizar binarios
cache="${XDG_CACHE_HOME:-$HOME/.cache}/lsch_generator"
ort="$cache/onnxruntime-linux-$arch-$version"
if [ ! -d "$ort" ]; then
  mkdir -p "$cache"
  curl -fL "https://github.com/microsoft/onnxruntime/releases/download/v$version/onnxruntime-linux-$arch-$version.tgz" | tar xz -C "$cache"
fi
cmake -S "$root" -B "$cache/build" -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR="$ort"
cmake --build "$cache/build" -j 2
cp "$cache/build/lsch_generator" "$root/lsch_generator"
echo "Pronto. Rode, dentro de $root:  ./lsch_generator video.mp4"
