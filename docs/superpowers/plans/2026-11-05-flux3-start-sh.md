# flux3 start.sh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add repo-root `./start.sh` with `start|stop|restart|status|health|check|api` and zsh completion, wrapping existing `flux3 serve` (foreground, no pidfile).

**Architecture:** One executable bash script. `ROOT` is the script directory. Process matching uses `ps` + `awk` against `$ROOT/.venv/bin/flux3` + `serve` and `$ROOT/bin/{llama-server,sd-server}`. Health uses Python `urllib` against Tailscale IPv4. Tests invoke the script via `bash`; they never spawn uvicorn.

**Tech Stack:** bash, pytest `subprocess`, existing `flux3 serve` CLI.

**Spec:** `docs/superpowers/specs/2026-11-05-flux3-start-sh-design.md`

Implement on a git worktree of `main` (do not mix unrelated dirty files). Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the worktree. Do not `uv sync`. Do not stop the live GPU serve in herdr `wN:p4`.

---

## File structure

- Create: `start.sh` — command dispatcher
- Create: `tests/test_start_sh.py` — hermetic subprocess tests
- Modify: `README.md` — Serve section

---

### Task 1: Usage, help, unknown command

**Files:**
- Create: `tests/test_start_sh.py`
- Create: `start.sh`

- [ ] **Step 1: Write the failing tests**

```python
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "start.sh"


def _run(*args, script: Path | None = None) -> subprocess.CompletedProcess[str]:
    path = script or SCRIPT
    return subprocess.run(
        ["bash", str(path), *args],
        capture_output=True,
        text=True,
        cwd=path.parent,
    )


def test_help_exits_0_and_lists_commands():
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    text = result.stdout.lower()
    for word in ("start", "stop", "restart", "status", "health", "check", "api", "completion"):
        assert word in text, word


def test_no_args_is_help():
    result = _run()
    assert result.returncode == 0
    assert "start" in result.stdout.lower()


def test_unknown_command_exits_1():
    result = _run("nope")
    assert result.returncode == 1
    assert "start" in result.stderr.lower() or "usage" in result.stderr.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py::test_help_exits_0_and_lists_commands tests/test_start_sh.py::test_unknown_command_exits_1 -v`

Expected: FAIL (file not found or script missing)

- [ ] **Step 3: Write minimal `start.sh`**

```bash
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
```

`chmod +x start.sh`

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py -v`

Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add start.sh tests/test_start_sh.py
git update-index --chmod=+x start.sh
git commit -m "feat: start.sh usage and help"
```

---

### Task 2: `check`

**Files:**
- Modify: `tests/test_start_sh.py`
- Modify: `start.sh`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_start_sh.py`:

```python
def test_check_missing_in_empty_tree(tmp_path):
    dest = tmp_path / "start.sh"
    shutil.copy(SCRIPT, dest)
    result = _run("check", script=dest)
    assert result.returncode == 1
    out = result.stdout
    assert "MISSING venv" in out
    assert "MISSING llama-server" in out
    assert "MISSING sd-server" in out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py::test_check_missing_in_empty_tree -v`

Expected: FAIL (unknown command still hits default case)

- [ ] **Step 3: Implement `check`**

Add helpers and a `check` arm **before** the `*)` default. `ROOT` is already the script directory, so the copied script in `tmp_path` uses that tree.

```bash
ok() { echo "ok $1"; }
missing() { echo "MISSING $1"; FAIL=1; }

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
```

In the `case`:

```bash
  check)
    cmd_check
    ;;
```

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add start.sh tests/test_start_sh.py
git commit -m "feat: start.sh check for venv binaries tailscale gpu"
```

---

### Task 3: `completion zsh`

**Files:**
- Modify: `tests/test_start_sh.py`
- Modify: `start.sh`

- [ ] **Step 1: Write the failing test**

```python
def test_completion_zsh_lists_commands():
    result = _run("completion", "zsh")
    assert result.returncode == 0, result.stderr
    text = result.stdout
    for word in ("start", "stop", "restart", "status", "health", "check", "api", "completion"):
        assert word in text, word
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py::test_completion_zsh_lists_commands -v`

Expected: FAIL (exit 1 unknown command)

- [ ] **Step 3: Implement completion**

```bash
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
```

Case arm:

```bash
  completion)
    shift
    cmd_completion "$@"
    ;;
```

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add start.sh tests/test_start_sh.py
git commit -m "feat: start.sh zsh completion"
```

---

### Task 4: `api`

**Files:**
- Modify: `tests/test_start_sh.py`
- Modify: `start.sh`

- [ ] **Step 1: Write the failing test**

```python
def test_api_manual_contains_routes():
    result = _run("api")
    assert result.returncode == 0, result.stderr
    text = result.stdout
    assert "/health" in text
    assert "/v1/images/generations" in text
    assert "/v1/images/edits" in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py::test_api_manual_contains_routes -v`

Expected: FAIL

- [ ] **Step 3: Implement `api`**

```bash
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
```

Case: `api) cmd_api ;;`

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add start.sh tests/test_start_sh.py
git commit -m "feat: start.sh api manual"
```

---

### Task 5: start / stop / restart / status / health

**Files:**
- Modify: `tests/test_start_sh.py`
- Modify: `start.sh`

Do **not** spawn `flux3 serve` or uvicorn.

- [ ] **Step 1: Write the failing tests**

```python
def test_start_missing_venv(tmp_path):
    dest = tmp_path / "start.sh"
    shutil.copy(SCRIPT, dest)
    result = _run("start", script=dest)
    assert result.returncode == 1
    text = result.stderr + result.stdout
    assert "MISSING" in text


def test_status_stopped_in_empty_tree(tmp_path):
    dest = tmp_path / "start.sh"
    shutil.copy(SCRIPT, dest)
    result = _run("status", script=dest)
    assert result.returncode == 1
    assert "stopped" in result.stdout
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py::test_start_missing_venv tests/test_start_sh.py::test_status_stopped_in_empty_tree -v`

Expected: FAIL

- [ ] **Step 3: Implement process matching and remaining commands**

Add these functions to `start.sh`. Match **this** `ROOT` only. `ps` + `awk` `index()` so dots in `.venv` are literal.

```bash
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

cmd_stop() {
  local pids pid i
  pids="$(parent_pids || true)"
  if [[ -z "${pids}" ]]; then
    echo "stopped"
    stop_children
    exit 0
  fi
  for pid in $pids; do
    kill "$pid" 2>/dev/null || true
  done
  for i in $(seq 1 15); do
    if [[ -z "$(parent_pids || true)" ]]; then
      stop_children
      echo "stopped"
      exit 0
    fi
    sleep 1
  done
  echo "still running pid=$(parent_pids | head -1)" >&2
  exit 1
}

cmd_restart() {
  cmd_stop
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
except Exception as exc:
    print(f"health: unreachable")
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
```

Wire the case arms: `start)`, `stop)`, `restart)`, `status)`, `health)`.

`cmd_restart` calls `cmd_stop` which **exits**. Change `cmd_stop` so it does not `exit 0` when used from restart — use a helper:

```bash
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

cmd_restart() {
  do_stop
  cmd_start
}
```

Keep `cmd_stop` as `do_stop` + `exit $?` so `stop` still exits. `restart` calls `do_stop` then `cmd_start` (and `set -e` aborts if `do_stop` returns 1).

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py -v`

Expected: all PASS. Do not hit live serve via `start`.

- [ ] **Step 5: Commit**

```bash
git add start.sh tests/test_start_sh.py
git commit -m "feat: start.sh start stop restart status health"
```

---

### Task 6: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Replace the Serve section**

Replace:

```markdown
## Serve (Tailscale only, port 3333, no auth)

```bash
export HF_HOME=/home/kwai/pods/flux3/.hf-cache
export HF_HUB_DISABLE_XET=1
unset HF_ENDPOINT
flux3 serve
```

`GET /health` is 503 until both children have loaded. CLI `generate` / `edit` need this server; they do not load models in-process.
```

with:

```markdown
## Serve (Tailscale only, port 3333, no auth)

```bash
./start.sh start      # foreground; Ctrl+C stops
./start.sh stop
./start.sh restart
./start.sh status
./start.sh health
./start.sh check
./start.sh api
```

zsh completion:

```zsh
eval "$(./start.sh completion zsh)"
```

`GET /health` is 503 until both children have loaded. CLI `generate` / `edit` need this server; they do not load models in-process. `./start.sh start` sets `HF_HOME` (default `.hf-cache`), `HF_HUB_DISABLE_XET=1`, and unsets `HF_ENDPOINT` / `HF_HUB_OFFLINE`.
```

Keep ## Config, CLI, API, Tests unchanged.

- [ ] **Step 2: Run the full unit suite**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest -q`

Expected: previous tests plus start.sh tests all PASS (gpu tests still deselected).

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: start.sh as the serve entrypoint"
```

---

## Self-review (spec coverage)

| Spec item | Task |
|---|---|
| usage / --help / unknown | 1 |
| check five items | 2 |
| completion zsh | 3 |
| api manual + TS substitute | 4 |
| start env + exec + already running | 5 |
| stop SIGTERM 15s, leftover children | 5 |
| restart stop then start | 5 |
| status pid / stopped / health line | 5 |
| health urllib JSON ok | 5 |
| process matching this ROOT | 5 |
| README + zsh eval | 6 |
| no pidfile / no live serve tests | all |
| start.sh executable | 1 (`chmod=+x`) |
