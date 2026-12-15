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
  uv pip install --python .venv-gui/bin/python 'websockets>=15'
fi

# An explicit URL always means attach only, even if it points at localhost.
remote=${LIVE_SUBTITLE_URL:-}
for arg in "$@"; do
  case "$arg" in
    --url|--url=*|-h|--help) remote=1 ;;
  esac
done
if [[ -n "$remote" ]]; then
  exec .venv-gui/bin/python -m gui.app "$@"
fi

LIVE_SUBTITLE_URL=$(.venv-gui/bin/python - <<'PY'
from pathlib import Path
from app.config import Config
path = Path('config.toml')
cfg = Config.load(path if path.is_file() else None)
host = {'0.0.0.0': '127.0.0.1', '::': '::1'}.get(cfg.host, cfg.host)
if ':' in host:
    host = f'[{host}]'
print(f'http://{host}:{cfg.port}')
PY
)
export LIVE_SUBTITLE_URL
if ! curl --noproxy "*" -sf --max-time 2 "$LIVE_SUBTITLE_URL/api/status" >/dev/null 2>&1; then
  echo "字幕后台未运行，正在启动 ..."
  setsid scripts/run.sh > gui-backend.log 2>&1 &
  BACKEND_PID=$!
  ready=""
  for _ in $(seq 1 240); do
    if curl --noproxy "*" -sf --max-time 1 "$LIVE_SUBTITLE_URL/api/status" >/dev/null 2>&1; then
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

.venv-gui/bin/python -m gui.app "$@"
