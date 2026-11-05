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

cmd="${1:-}"
case "$cmd" in
  ""|-h|--help)
    usage
    exit 0
    ;;
  *)
    usage >&2
    exit 1
    ;;
esac
