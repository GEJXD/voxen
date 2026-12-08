#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${LLAMA_BIN:-$ROOT/bin/llama-b13043}"
MODEL="${MT_MODEL:-$ROOT/models/Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf}"
PORT="${MT_PORT:-8080}"
NGL="${MT_NGL:-99}"

if [[ ! -x "$BIN/llama-server" ]]; then
  echo "llama-server not found at $BIN" >&2
  exit 1
fi
if [[ ! -f "$MODEL" ]]; then
  echo "MT model not found at $MODEL" >&2
  exit 1
fi

export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$BIN/llama-server" \
  -m "$MODEL" \
  -c 4096 \
  --host 127.0.0.1 \
  --port "$PORT" \
  -ngl "$NGL" \
  -np 1 \
  --jinja \
  --no-webui
