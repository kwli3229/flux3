# flux3 studio UI

Restyle the Tailscale page at `GET /` into a split generate/edit studio. Edit is the default tab. Add `GET /v1/jobs` (metadata list) so the page can show the live queue and recent results.

## Goal

Open `http://<tailscale-ipv4>:3333/` and get a quiet dark studio: form on the left, large PNG on the right, queue under the form, thumbnail strip under the image. Same origin, no auth, no new port.

## Non-goals

- New listen port, LAN bind, auth, HTTPS
- React/Vite or a separate frontend build
- Persist jobs across `serve` restart
- Reorder reference images
- Server-side thumbnails or `b64` on the list endpoint
- Websockets, progress percent, sample-step counts
- Live GPU tests of generate/edit from the page
- Per-user job lists (the tailnet shares one queue)

## Serving

Files stay in `src/flux3/static/` (`index.html`, `style.css`, `app.js`). `GET /` and `/static` stay as they are.

## Look

Quiet studio: near-black background (`#0c0d10`), warm text (`#e8e6e1`), muted chrome (`#15171c` / `#2a2d33`), one warm accent on **Run** (`#c4b5a0` on `#111`). System UI font. Health is a small `ok` / `loading` / `down` label, not a loud pill.

Split layout from ~800px width: form column ~38% left, result column right. Narrower: form stacked above result.

Header: `flux3` (small caps) and health + model id.

## Tabs

**Edit** is selected on load. **Generate** is the other tab.

Shared fields: prompt (required), size (Generate default `1024x1024`; Edit empty = first image), steps 4–16 default 16, seed omit if empty, lora comma-separated as today.

## Edit refs

On Edit, a drop well: click to pick or drop files. 1–10 images. Order is drop/pick order = first image, second image, … Thumbnails with × to remove. Generate hides the well.

## Run and jobs

POST generate/edit as today (JSON / multipart). 202 → poll `GET /v1/jobs/{id}` every 1s for up to 30 minutes. Status on the form: `queued (N ahead)` / `running`. On `succeeded`, show PNG, revised prompt, download `flux3.png`. Revoke previous blob URLs. Keep the last image on error.

429: show `queue is full`. 503: model still loading. Failed job / GET 404 / timeout: `error.message` (or `timed out waiting for job`). Disable Run while a job the page submitted is in flight.

## Queue and gallery

Poll `GET /v1/jobs` every ~1s while the page is open.

**Queue** (left, under the form): `queued` and `running` jobs, FIFO order (running first, then queued by position). Show id prefix, kind, status / `queued (N ahead)`. **Cancel** on queued rows → `DELETE /v1/jobs/{id}`. 409 if it already started.

**Gallery** (under the result): terminal jobs, newest `created` first. Succeeded rows are clickable; click → `GET /v1/jobs/{id}` and show that PNG. Until clicked, a slot is prompt snippet + status, not a bitmap. Failed/cancelled rows show as error text, not a thumb. Highlight the job currently in the result pane.

Anyone on the tailnet sees the same list. Restart wipes it (1 hour TTL as today).

## `GET /v1/jobs`

New collection route. 200:

```json
{
  "object": "list",
  "data": [ { "id": "job_…", "object": "job", "created": 1730000000, "kind": "edit", "status": "succeeded", "queue_position": null, "result": null, "error": null, "prompt": "make it night" } ]
}
```

Each element is the existing job object **plus** `prompt` (the user prompt, not the pup caption). `result` is always `null` on the list (no `b64_json`). `error` may be filled for `failed` jobs (message/type only is enough; same inner object as GET-by-id is fine).

Newest `created` first. Includes every job still in the store (queued, running, succeeded, failed, cancelled) until TTL.

`GET /v1/jobs/{id}` is unchanged (inline PNG on success).

`start.sh api` and README mention `GET /v1/jobs`.

## Tests

FakeEngine, no GPU, no JS harness.

- `GET /` HTML contains `Generate` and `Edit`; Edit is the default selected tab (e.g. `tab-edit` has `active`, or equivalent)
- `GET /v1/jobs` → 200, `object=list`, `data` is a list, no `b64_json` anywhere in the body, succeeded jobs have `prompt` and `result: null`
- List newest first; queued/running included
- Existing generate/edit 202, GET-by-id, DELETE, 429 tests still pass
- `app.js` contains `/v1/jobs` and a drop-related string (`drop` or `dragover`)
- `style.css` uses the studio background `#0c0d10`

## Docs

README serve blurb: studio at `http://<tailscale-ip>:3333/` (Edit default, generate/edit, queue + recent results). Restart `serve` after deploy so static files reload.
