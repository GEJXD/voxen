#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BACKEND_PID=""
cleanup() {
  if [[ -n "$BACKEND_PID" ]]; then
    kill -- -"$BACKEND_PID" 2>/dev/null || kill "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ ! -x .venv-gui/bin/python ]]; then
  echo "creating GUI environment ..."
  uv venv --python /usr/bin/python3 --system-site-packages .venv-gui
  uv pip install --python .venv-gui/bin/python websockets
fi

if ! curl --noproxy "*" -sf --max-time 2 http://127.0.0.1:8765/api/status >/dev/null 2>&1; then
  echo "字幕后台未运行，正在启动 ..."
  setsid scripts/run.sh > gui-backend.log 2>&1 &
  BACKEND_PID=$!
  ready=""
  for _ in $(seq 1 240); do
    if curl --noproxy "*" -sf --max-time 1 http://127.0.0.1:8765/api/status >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
      echo "后台启动失败；gui-backend.log 末尾：" >&2
      tail -20 gui-backend.log >&2 || true
      exit 1
    fi
    sleep 0.5
  done
  if [[ -z "$ready" ]]; then
    echo "等待字幕后台超时；见 gui-backend.log" >&2
    exit 1
  fi
  echo "字幕后台已就绪"
fi

exec_app() {
  .venv-gui/bin/python -m gui.app "$@"
}
exec_app "$@"
