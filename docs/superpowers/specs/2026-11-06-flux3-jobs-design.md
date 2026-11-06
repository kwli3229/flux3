# flux3 job queue (generate + edit)

In-process FIFO jobs so generate and edit no longer hold the HTTP request for the whole GPU run. One queue serves both.

## Goal

```bash
# POST returns 202 immediately
curl -s -D - http://$TS:3333/v1/images/generations \
  -H 'content-type: application/json' \
  -d '{"model":"flux-3-klein","prompt":"a red bicycle"}'
# HTTP/1.1 202
# Location: /v1/jobs/job_…
# {"id":"job_…","object":"job","status":"queued","kind":"generate",…}

# poll until succeeded; PNG is inline
curl -s http://$TS:3333/v1/jobs/job_…
```

`flux3 generate` / `flux3 edit` stay one command: they POST, poll, print job id and queue status on stderr, then write the PNG.

The Tailscale page at `GET /` polls the same way and shows `queued (N ahead)` / `running` / error.

## Non-goals

- `GET /v1/jobs` collection
- Persist jobs across `serve` restart
- Cancel a running job
- Resume GPU work after crash
- Auth, webhooks, progress percent, sample-step counts
- Passing through sd.cpp’s own job poll (a flux3 job wraps pup + sd)
- CLI auto-retry of 429
- A JS unit-test harness

## Breaking change

`POST /v1/images/generations` and `POST /v1/images/edits` no longer return 200 with the image. An accepted request always returns 202. Curl examples, tests, README, `start.sh api`, and the web UI follow the poll path.

Request bodies stay as today (JSON generate, multipart edits).

## Constants

Pin in `src/flux3/constants.py`:

| Name | Value |
|---|---|
| `MAX_QUEUED_JOBS` | 8 (waiting only; the running job does not count) |
| `JOB_TTL_SECONDS` | 3600 |
| `JOB_POLL_INTERVAL_S` | 1.0 (CLI and UI) |
| `JOB_WAIT_SECONDS` | 1800 (CLI overall wait after 202) |

Job id: `job_` + `uuid.uuid4().hex`.

## HTTP API

Validation stays synchronous on POST. Invalid requests never become jobs.

| Request | Success | Notes |
|---|---|---|
| `POST /v1/images/generations` | 202 | enqueue `kind=generate` |
| `POST /v1/images/edits` | 202 | enqueue `kind=edit` |
| `GET /v1/jobs/{id}` | 200 | job object; 404 if unknown or TTL expired |
| `DELETE /v1/jobs/{id}` | 200 | cancel only if `queued` |

202 includes header `Location: /v1/jobs/{id}`. Body is the job object.

Immediate POST errors (no job created):

- 400 invalid request (same envelope as today)
- 503 model still loading (same as today)
- 429 queue full: already 8 jobs with `status=queued`. New `RateLimitError` (`type: rate_limit_error`, status 429, message `queue is full`). Header `Retry-After: 30`.

GET is 200 whenever the job still exists, including `failed` and `cancelled`. GPU failure is a job field, not GET 500.

DELETE:

- `queued` → 200, same job object with `status=cancelled`. The worker never runs it.
- `running` / `succeeded` / `failed` / `cancelled` → 409, error envelope, message `job is not queued`. Use `ServerError` with `status_code=409`.
- unknown or expired → 404, `ServerError` with `status_code=404`, message `job not found`.

No `GET /v1/jobs` list. `GET /health` and `GET /v1/models` unchanged.

### Job object

Always these keys:

```json
{
  "id": "job_ab12…",
  "object": "job",
  "created": 1730000000,
  "kind": "generate",
  "status": "queued",
  "queue_position": 2,
  "result": null,
  "error": null
}
```

`kind`: `generate` | `edit`.

`status`: `queued` | `running` | `succeeded` | `failed` | `cancelled`.

`queue_position`: number of jobs ahead in the FIFO, only when `status=queued`. `0` means this job is next to run. `null` for every other status.

On `succeeded`, `result` is today’s OpenAI image payload:

```json
{
  "created": 1730000000,
  "data": [
    {
      "b64_json": "<png base64>",
      "revised_prompt": "<pup caption>"
    }
  ],
  "size": "1024x1024",
  "output_format": "png"
}
```

On `failed`, `error` is the inner object from today’s `error_body`:

```json
{
  "message": "human readable",
  "type": "server_error",
  "param": null,
  "code": null
}
```

## Queue and worker

In-RAM on the `serve` process. New module `src/flux3/jobs.py`. FastAPI holds it on `app.state` next to the engine. A worker thread starts with the app (lifespan) and stops on shutdown.

- Dict of jobs by id plus a FIFO of queued ids.
- Worker dequeues, sets `running`, drops stored edit input images from the job record, calls `engine.generate` or `engine.edit` with the existing signatures, then `succeeded` (PNG + revised_prompt + size) or `failed`.
- `Flux3Error` during the run → `failed` with that error’s fields. Any other exception → `failed` as `ServerError`.
- FIFO: the first accepted POST runs first. Generate and edit share the queue.
- Cap: POST is 429 when `queued` count is already `MAX_QUEUED_JOBS`. The running job does not count. Terminal jobs do not count. One running + 8 queued is allowed.
- Edit jobs keep reference image bytes until the job starts running or is cancelled, then drop them.
- Terminal jobs (`succeeded` / `failed` / `cancelled`) keep `result`/`error` until `JOB_TTL_SECONDS` after they entered that state, then the store deletes them and GET is 404.
- Expire lazily on GET/DELETE and on a sweep from the worker loop (at least every 60s).
- Process restart wipes the queue. No disk.

The engine’s existing GPU lock can stay. The worker is the only generate/edit caller on the API path.

## CLI

`flux3 generate` and `flux3 edit` hide the poll: still one command, one output PNG.

HTTP path:

1. POST with timeout 30s (enqueue, not the GPU run).
2. 400 / 503 / other mapped HTTP errors: existing `_result_from_http` / `_exit_for`.
3. 429: print the error message, exit nonzero. Do not retry.
4. 202: print to stderr `job_… queued (N ahead)` (N from `queue_position`). Poll `GET /v1/jobs/{id}` every `JOB_POLL_INTERVAL_S`. Reprint stderr only when `status` or `queue_position` changes (`job_… running`, and so on). Give up after `JOB_WAIT_SECONDS` with `ServerError`.
5. `succeeded`: unwrap `result` the same way today’s 200 body is unwrapped, write PNG. `--verbose` still prints seed / revised prompt.
6. `failed`: `_exit_for` from the job `error` fields.
7. `cancelled`: `ServerError`, message `job was cancelled`.
8. GET 404 after a 202 (restart or TTL): `ServerError`, message `job not found`.

The in-process engine path (tests; production still requires `flux3 serve`) calls `engine.generate` / `engine.edit` directly. No jobs.

## Web UI

Generate and Edit tabs:

- POST as today.
- On 202, poll GET every 1s.
- Status text: `queued (N ahead)` / `running`, then success or error.
- On `succeeded`, decode `result.data[0].b64_json` as today.
- On POST 400/429/503 or job `failed`, show `error.message`. Keep the last image. Revoke blob URLs as today.
- Disable submit while a job is in flight.

## Docs

`start.sh api` and README document 202, `GET /v1/jobs/{id}`, DELETE (queued only), and the 429 cap. Curl examples POST then poll GET.

## Tests

FakeEngine, no GPU.

- POST generate/edit → 202, `Location`, job id, `kind`
- GET while queued → `queue_position`; after the worker runs → `succeeded` with inline `result` matching today’s image JSON
- FIFO: two generate jobs, first completes first
- 8 queued + another POST → 429, `Retry-After: 30`, no ninth queued job
- One running + 8 queued is accepted
- DELETE queued → 200 cancelled, worker never runs it
- DELETE running → 409, job still finishes
- Invalid POST → 400, no job
- Engine not ready → 503, no job
- Engine raises `Flux3Error` after start → GET 200, `status=failed`, error object filled
- Unknown id and expired TTL → 404
- CLI polls, prints job id on stderr, writes PNG
- CLI 429 exits nonzero without looping
- Existing health / models / `GET /` UI tests still pass

No live GPU test of the queue in unit tests.

## Files

- `src/flux3/constants.py`, `errors.py`, new `jobs.py`, `api.py`, `cli.py`
- `src/flux3/static/app.js` (HTML/CSS only if status needs a new node)
- `start.sh`, `README.md`
- `tests/test_api.py`, `tests/test_cli.py`, new `tests/test_jobs.py`
