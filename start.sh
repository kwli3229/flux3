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

POST /v1/images/generations
  curl http://${ts}:${PORT}/v1/images/generations \\
    -H 'Content-Type: application/json' \\
    -d '{"model":"flux-3-klein","prompt":"a red fox in snow","size":"1024x1024"}' \\
    | jq -r '.data[0].b64_json' | base64 -d > fox.png

POST /v1/images/edits
  curl http://${ts}:${PORT}/v1/images/edits \\
    -F 'prompt=make it night' \\
    -F 'image=@fox.png' \\
    | jq -r '.data[0].b64_json' | base64 -d > night.png

OpenAI SDKs: base_url=http://${ts}:${PORT}/v1 with any dummy API key (ignored).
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

cmd="${1:-}"
case "$cmd" in
  ""|-h|--help)
    usage
    exit 0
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
