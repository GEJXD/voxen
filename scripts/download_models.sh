#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p models bin

LLAMA_BUILD="${LLAMA_BUILD:-b13043}"

if [[ ! -d models/Qwen3-ASR-1.7B ]]; then
  .venv/bin/hf download Qwen/Qwen3-ASR-1.7B --local-dir models/Qwen3-ASR-1.7B
fi

if [[ ! -f models/Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf ]]; then
  curl -L -o models/Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf \
    https://huggingface.co/febilly/Hy-MT3-1.8B-StreamRevise-GGUF/resolve/main/Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf
fi

if [[ ! -x bin/llama-$LLAMA_BUILD/llama-server ]]; then
  tmp="$(mktemp -d)"
  curl -L -o "$tmp/llama.tar.gz" \
    "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_BUILD/llama-$LLAMA_BUILD-bin-ubuntu-cuda-13.5-x64.tar.gz"
  curl -L -o "$tmp/cudart.tar.gz" \
    "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_BUILD/cudart-llama-$LLAMA_BUILD-bin-ubuntu-cuda-13.5-x64.tar.gz"
  tar xzf "$tmp/llama.tar.gz" -C bin
  tar xzf "$tmp/cudart.tar.gz" -C bin
  rm -rf "$tmp"
fi

echo "models and llama.cpp binaries ready"
