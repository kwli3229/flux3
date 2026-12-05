#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${FLUX3_PORT:-3333}"

usage() {
  cat <<EOF
Usage: $(basename "$0") <command>

Commands:
  start            Start flux3 serve in the foreground
  stop             Stop this repo's flux3 serve
  restart          stop then start
  status           pid + health
  health           GET /health (exit 0 if ok)
  check            venv, binaries, tailscale, gpu
  api              print API manual
  completion zsh   print zsh completion script
EOF
}

ok() { echo "ok $1"; }
missing() { echo "MISSING $1"; FAIL=1; }

ts_ip() {
  tailscale ip -4 2>/dev/null | head -1 || true
}

cmd_api() {
  local ts
  ts="$(ts_ip)"
  [[ -n "$ts" ]] || ts="<tailscale-ip>"
  cat <<EOF
flux3 OpenAI-compatible API (no auth)

Base: http://${ts}:${PORT}

GET /health
  curl http://${ts}:${PORT}/health

GET  /v1/models              → list stack ids; loaded one has loaded: true
POST /v1/stacks/load         → {"id":"<stack>"} recycle GPU children (health 503 while swapping)

  curl http://${ts}:${PORT}/v1/models
  curl -s -X POST http://${ts}:${PORT}/v1/stacks/load \
    -H 'content-type: application/json' \
    -d '{"id":"flux-3-klein"}'

FLUX3_STACK selects the stack at start (default inkling-2-mini-uncensored-nvfp4-basalt). ./start.sh start leaves it in the environment for exec flux3 serve.
FLUX3_CANCEL_COOLDOWN_SECONDS controls how long cancelled jobs appear in the job list (default 1, 0 hides them immediately).

POST /v1/jobs/images/generations  → 202 job (queue cap 8 waiting, then 429 Retry-After: 30)
POST /v1/jobs/images/edits        → 202 job
POST /v1/images/captions     → 200 {text, model} (multipart image, optional prompt)
GET  /v1/jobs/{id}           → poll until succeeded (JPEG in result.data[0].b64_json)
GET  /v1/jobs/{id}/jpeg      → JPEG sidecar (quality 85)
GET  /v1/jobs/{id}/png       → lossless PNG file
DELETE /v1/jobs/{id}         → cancel if still queued
GET  /v1/jobs                → list jobs (metadata; no PNG). Newest first.

  JOB=\$(curl -s -D - http://${ts}:${PORT}/v1/jobs/images/generations \\
    -H 'Content-Type: application/json' \\
    -d '{"model":"flux-3-klein","prompt":"a red fox in snow","size":"1024x1024"}' \\
    | awk 'BEGIN{IGNORECASE=1} /^location:/{print \$2}' | tr -d '\\r')
  while body=\$(curl -s "http://${ts}:${PORT}\${JOB}"); do
    status=\$(printf '%s' "\$body" | jq -r '.status')
    case "\$status" in
      succeeded) break ;;
      failed|cancelled) printf '%s\\n' "\$body" | jq -r '.error.message // .status' >&2; exit 1 ;;
    esac
    sleep 1
  done
  printf '%s' "\$body" | jq -r '.result.data[0].b64_json' | base64 -d > fox.jpg
  curl -o fox.png "http://${ts}:${PORT}\${JOB}/png"

  JOB=\$(curl -s -D - http://${ts}:${PORT}/v1/jobs/images/edits \\
    -F 'prompt=make it night' \\
    -F 'image=@fox.png' \\
    | awk 'BEGIN{IGNORECASE=1} /^location:/{print \$2}' | tr -d '\\r')
  while body=\$(curl -s "http://${ts}:${PORT}\${JOB}"); do
    status=\$(printf '%s' "\$body" | jq -r '.status')
    case "\$status" in
      succeeded) break ;;
      failed|cancelled) printf '%s\\n' "\$body" | jq -r '.error.message // .status' >&2; exit 1 ;;
    esac
    sleep 1
  done
  printf '%s' "\$body" | jq -r '.result.data[0].b64_json' | base64 -d > night.jpg

  curl -s http://${ts}:${PORT}/v1/images/captions \\
    -F 'image=@fox.png' \\
    -F 'prompt=what is in this image' | jq -r .text

OpenAI SDKs: base_url=http://${ts}:${PORT}/v1 with any dummy API key (ignored) for models/health.
Standard /v1/images/generations and /v1/images/edits return 200 with completed PNG data[].b64_json. The /v1/jobs/images/* routes return 202 for polling. Captions is 200, no poll.
EOF
}

cmd_check() {
  FAIL=0
  if [[ -x "$ROOT/.venv/bin/flux3" ]]; then ok venv; else missing venv; fi
  if [[ -x "$ROOT/bin/llama-server" ]]; then ok llama-server; else missing llama-server; fi
  if [[ -x "$ROOT/bin/sd-server" ]]; then ok sd-server; else missing sd-server; fi
  if tailscale ip -4 >/dev/null 2>&1 && [[ -n "$(tailscale ip -4 2>/dev/null | head -1)" ]]; then
    ok tailscale
  else
    missing tailscale
  fi
  if nvidia-smi -L >/dev/null 2>&1 || [[ -e /dev/nvidia0 ]]; then
    ok gpu
  else
    missing gpu
  fi
  LORA_DIR="${FLUX3_LORA_DIR:-$ROOT/models/loras}"
  if [[ -d "$LORA_DIR" ]]; then
    ok lora-dir
  else
    echo "MISSING lora-dir"
  fi
  exit "$FAIL"
}

cmd_completion() {
  if [[ "${1:-}" != "zsh" ]]; then
    echo "usage: $(basename "$0") completion zsh" >&2
    exit 1
  fi
  cat <<'EOF'
_flux3_start() {
  local -a cmds
  cmds=(start stop restart status health check api completion)
  if (( CURRENT == 2 )); then
    _describe 'command' cmds
    return
  fi
  if (( CURRENT == 3 )) && [[ ${words[2]} == completion ]]; then
    local -a shells
    shells=(zsh)
    _describe 'shell' shells
    return
  fi
}
compdef _flux3_start start.sh
compdef _flux3_start ./start.sh
EOF
}

parent_pids() {
  ps -eo pid=,args= | awk -v r="${ROOT}/.venv/bin/flux3" '
    index($0, r) && $0 ~ /[[:space:]]serve([ [:space:]]|$)/ { print $1 }
  '
}

child_pids() {
  ps -eo pid=,args= | awk -v a="${ROOT}/bin/llama-server" -v b="${ROOT}/bin/sd-server" '
    index($0, a) || index($0, b) { print $1 }
  '
}

stop_children() {
  local pid
  for pid in $(child_pids); do
    kill "$pid" 2>/dev/null || true
  done
}

do_stop() {
  local pids pid i
  pids="$(parent_pids || true)"
  if [[ -z "${pids}" ]]; then
    echo "stopped"
    stop_children
    return 0
  fi
  for pid in $pids; do
    kill "$pid" 2>/dev/null || true
  done
  for i in $(seq 1 15); do
    if [[ -z "$(parent_pids || true)" ]]; then
      stop_children
      echo "stopped"
      return 0
    fi
    sleep 1
  done
  echo "still running pid=$(parent_pids | head -1)" >&2
  return 1
}

cmd_stop() {
  do_stop
  exit $?
}

cmd_start() {
  local pid
  pid="$(parent_pids | head -1 || true)"
  if [[ -n "${pid}" ]]; then
    echo "already running pid=${pid}" >&2
    exit 1
  fi
  if [[ ! -x "$ROOT/.venv/bin/flux3" ]]; then
    echo "MISSING venv" >&2
    exit 1
  fi
  cd "$ROOT"
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
  export HF_HOME="${HF_HOME:-$ROOT/.hf-cache}"
  export HF_HUB_DISABLE_XET=1
  unset HF_ENDPOINT HF_HUB_OFFLINE
  exec flux3 serve
}

cmd_restart() {
  do_stop
  cmd_start
}

http_health() {
  local ts py url
  ts="$(ts_ip)"
  if [[ -z "$ts" ]]; then
    echo "health: unreachable"
    return 1
  fi
  url="http://${ts}:${PORT}/health"
  py="$ROOT/.venv/bin/python"
  [[ -x "$py" ]] || py=python3
  "$py" - "$url" <<'PY'
import json, sys, urllib.error, urllib.request
url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=5) as r:
        body = r.read().decode()
        print(body)
        data = json.loads(body)
        sys.exit(0 if r.status == 200 and data.get("status") == "ok" else 1)
except urllib.error.HTTPError as e:
    print(e.read().decode(errors="replace"))
    sys.exit(1)
except Exception:
    print("health: unreachable")
    sys.exit(1)
PY
}

cmd_health() {
  http_health
}

cmd_status() {
  local pid
  pid="$(parent_pids | head -1 || true)"
  if [[ -z "${pid}" ]]; then
    echo "stopped"
    http_health || true
    exit 1
  fi
  echo "running pid=${pid}"
  ps -p "$pid" -o args= || true
  http_health || true
  exit 0
}

cmd="${1:-}"
case "$cmd" in
  ""|-h|--help)
    usage
    exit 0
    ;;
  start)
    cmd_start
    ;;
  stop)
    cmd_stop
    ;;
  restart)
    cmd_restart
    ;;
  status)
    cmd_status
    ;;
  health)
    cmd_health
    ;;
  check)
    cmd_check
    ;;
  api)
    cmd_api
    ;;
  completion)
    shift
    cmd_completion "$@"
    ;;
  *)
    usage >&2
    exit 1
    ;;
esac
