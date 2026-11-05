# flux3 `start.sh` service helper

Repo-root bash helper to start/stop the Tailscale `flux3 serve` process in the **foreground**, plus status/health/check and an API cheat sheet. No pidfile, no log file.

This does not replace `flux3 serve`. It wraps env + process matching around the existing CLI.

## Goal

From the repo root:

```bash
./start.sh start      # blocking; Ctrl+C stops
./start.sh stop
./start.sh restart
./start.sh status
./start.sh health
./start.sh check
./start.sh api
eval "$(./start.sh completion zsh)"
```

## Non-goals

- Daemonize / systemd / launchd
- Pidfile or `run/flux3.log`
- SIGKILL on stop
- Starting a real serve in unit tests
- Changing FastAPI routes or GGUFEngine
- Binding children to Tailscale

## Commands

Unknown command: print usage on stderr, exit 1. `--help` / `-h` / no args: print usage on stdout, exit 0.

Port: `FLUX3_PORT` if set, else `3333`.
Repo root: directory containing `start.sh` (`ROOT`).
Python: `"$ROOT/.venv/bin/python"` when present, else `python3`.

### `start`

If this repo’s `flux3 serve` parent is already running: print pid and `already running` on stderr, exit 1.

Otherwise:

1. `cd "$ROOT"`
2. `source "$ROOT/.venv/bin/activate"` (fail if `.venv/bin/flux3` is missing)
3. `export HF_HOME="${HF_HOME:-$ROOT/.hf-cache}"`
4. `export HF_HUB_DISABLE_XET=1`
5. `unset HF_ENDPOINT HF_HUB_OFFLINE`
6. `exec flux3 serve` (foreground; honors `FLUX3_PORT` via existing CLI)

Logs stay on the terminal. Ctrl+C → uvicorn/engine atexit stops children.

### `stop`

Find this repo’s parent (see Process matching). If none: print `stopped` and still SIGTERM leftover children from this repo, then exit 0.

If parent exists: SIGTERM it, wait up to 15 seconds. Parent exit is enough; `GGUFEngine.close` already SIGTERMs children.

If parent is gone after wait but `$ROOT/bin/llama-server` or `$ROOT/bin/sd-server` processes remain: SIGTERM those.

If parent still running after 15s: print pid on stderr, exit 1. Do not SIGKILL.

### `restart`

`stop` then `start` (blocks in this terminal on `start`). If `stop` fails, do not start.

### `status`

Print:

- `running pid=<pid>` and cmdline, or `stopped`
- one extra line: health body or `health: unreachable`

Exit 0 if parent is running, 1 if not. HTTP 503 while loading is still `running` (exit 0). Use `health` for ready-or-not.

### `health`

`GET http://<tailscale-ipv4>:<port>/health` via Python `urllib` (not curl). Print the response body (or a one-line error). Exit 0 only when HTTP 200 and the JSON contains `"status":"ok"`. Connection refused, timeout, 503, or missing Tailscale → exit 1.

### `check`

One line per item: `ok <name>` or `MISSING <name>`. Exit 0 only if all five pass.

| Item | Pass when |
|---|---|
| venv | `$ROOT/.venv/bin/flux3` is executable |
| llama-server | `$ROOT/bin/llama-server` is executable |
| sd-server | `$ROOT/bin/sd-server` is executable |
| tailscale | `tailscale ip -4` prints an IPv4 |
| gpu | `nvidia-smi -L` succeeds, **or** `/dev/nvidia0` exists |

### `api`

Print the API manual to stdout (exit 0). Substitute the live Tailscale IPv4 when `tailscale ip -4` works; otherwise the placeholder `<tailscale-ip>`.

Must include:

- Base URL `http://<ip>:<port>`
- `GET /health`
- `POST /v1/images/generations` JSON (`model`, `prompt`, `size`)
- `POST /v1/images/edits` multipart (`prompt`, `image=@…`)
- OpenAI SDK note: `base_url=http://<ip>:<port>/v1`, any dummy API key (ignored)

Same examples as README API section.

### `completion zsh`

Print a zsh completion script to stdout (exit 0). User installs with:

```zsh
eval "$(./start.sh completion zsh)"
```

The script completes the **first** argument of `start.sh` and `./start.sh` to:

`start stop restart status health check api completion`

After `completion`, the next word completes to `zsh` only. No extra file completion on those words.

## Process matching

Only this checkout:

- **Parent:** a process whose argv contains `"$ROOT/.venv/bin/flux3"` and the word `serve` (covers `flux3 serve` and `python …/flux3 serve`).
- **Children:** argv is `"$ROOT/bin/llama-server"` or `"$ROOT/bin/sd-server"` (absolute path as spawned by supervisor).

Do not match a `flux3 serve` from another directory or another venv.

## Layout

- Create: `start.sh` (executable) at repo root
- Modify: `README.md` Serve section to document the commands and the zsh eval line
- Create: `tests/test_start_sh.py` (invokes the script; no live serve)

## Tests

No live GPU, no `flux3 serve` spawn.

- unknown command → exit 1, usage on stderr
- `--help` → exit 0, usage on stdout, lists `start`, `stop`, `api`, `completion`
- `check` is hermetic: copy `start.sh` into `tmp_path` (no `.venv`, no `bin/`) and run `bash tmp_path/start.sh check`. `ROOT` is the script’s directory, so the run must print `MISSING venv`, `MISSING llama-server`, `MISSING sd-server` and exit 1. `tailscale` and `gpu` lines still reflect the host; tests do not assert those two.
- `completion zsh` stdout contains each command name `start`, `stop`, `restart`, `status`, `health`, `check`, `api`, `completion`
- `api` stdout contains `/v1/images/generations` and `/v1/images/edits` and `/health`
- Do not spawn `flux3 serve` or uvicorn in tests. No live `start`/`stop` tests.

## Errors

| Situation | Exit | Message |
|---|---|---|
| unknown command | 1 | usage on stderr |
| start already running | 1 | `already running pid=…` |
| start missing venv | 1 | `MISSING venv` (or source activate fails) |
| stop timeout 15s | 1 | parent pid still running |
| health not ok | 1 | body or unreachable |
| check any miss | 1 | `MISSING …` lines |

## README

Replace the raw `export HF_HOME=…; flux3 serve` block with `./start.sh start` as the documented way to serve. Keep CLI/API curl examples. Add zsh:

```zsh
eval "$(./start.sh completion zsh)"
```
