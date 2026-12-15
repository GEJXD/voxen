#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
for arg in "$@"; do
  if [[ "$arg" == --help || "$arg" == -h ]]; then
    exec "$PY" -m app.server --help
  fi
done

# Use one source of truth for the CLI, TOML and llama-server launcher.
if [[ -n "${MT_PORT:-}" ]]; then
  set -- --mt-url "http://127.0.0.1:$MT_PORT" "$@"
fi
MT_URL=$("$PY" - "$@" <<'PY'
from app.server import build_parser, config_from_args
try:
    print(config_from_args(build_parser().parse_args()).mt_url.rstrip('/'))
except (OSError, ValueError) as exc:
    raise SystemExit(f'invalid configuration: {exc}')
PY
)
if [[ "$MT_URL" =~ ^http://(127\.0\.0\.1|localhost):([0-9]+)$ ]]; then
  export MT_PORT="${BASH_REMATCH[2]}"
else
  exec "$PY" -m app.server "$@"
fi
MT_PID=""
cleanup() {
  if [[ -n "$MT_PID" ]]; then
    kill "$MT_PID" 2>/dev/null || true
    wait "$MT_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if ! curl --noproxy "*" -sf --max-time 2 http://127.0.0.1:$MT_PORT/health >/dev/null 2>&1; then
  echo "starting Hy-MT3 llama-server ..."
  scripts/serve_mt.sh >> mt-server.log 2>&1 &
  MT_PID=$!
  ready=""
  for _ in $(seq 1 120); do
    if curl --noproxy "*" -sf --max-time 1 http://127.0.0.1:$MT_PORT/health >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "$MT_PID" 2>/dev/null; then
      echo "llama-server exited; see mt-server.log" >&2
      exit 1
    fi
    sleep 0.5
  done
  if [[ -z "$ready" ]]; then
    echo "timed out waiting for llama-server; see mt-server.log" >&2
    exit 1
  fi
  echo "translation server ready on :$MT_PORT"
else
  echo "using existing translation server on :$MT_PORT"
fi

"$PY" -m app.server "$@"
