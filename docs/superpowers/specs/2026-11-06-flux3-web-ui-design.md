# flux3 browser UI (generate + edit)

A single static page on the existing Tailscale FastAPI process. No new port, no auth.

## Goal

Open `http://<tailscale-ipv4>:3333/` in a browser on the tailnet. Two tabs: **Generate** (default) and **Edit**. The page calls the existing OpenAI-style APIs.

## Non-goals

- New listen port or LAN bind
- Auth / HTTPS
- React/Vite or server-rendered forms
- Live GPU tests of generate/edit from the page
- Gallery, history, or websocket progress
- Changing `/v1/images/*` contracts

## Serving

- Files live in `src/flux3/static/` (`index.html`; `style.css` / `app.js` allowed if the HTML would otherwise be hard to read).
- `create_app` registers `GET /` as `FileResponse` of `index.html` with `media_type="text/html"`.
- `/health`, `/v1/models`, `/v1/images/generations`, `/v1/images/edits` stay JSON/multipart as today.
- Static extra files, if any, are mounted at `/static`.

## Page

Title `flux3`. Health pill from `GET /health`: `ok` / `loading` (503) / `down` (network). Poll health on load and every ~5s.

Shared fields on both tabs:

| Field | Behavior |
|---|---|
| prompt | required |
| size | Generate default `1024x1024`; options include `2048x2048` and a custom `WxH` text. Edit: empty = omit (first image size). |
| steps | default 16, clamp 4–16 |
| seed | empty omits the field |
| lora | optional text: `name` or `name:0.8`, comma-separated → JSON list or repeated form `lora` |

**Generate tab:** `POST /v1/images/generations` JSON (`model: flux-3-klein`, prompt, size, optional seed/steps/lora).

**Edit tab:** file input `multiple`, 1–10 images required. `POST /v1/images/edits` `FormData`: `prompt`, files as `image`, optional size/steps/seed/lora.

Submit: disable the button, show a waiting state. On 503, show loading message. On other errors, show `error.message` from the JSON body (or status text). On 200, decode `data[0].b64_json` to an `<img>`, show `revised_prompt`, offer download as `flux3.png`.

No API key. Same-origin `fetch`.

## Tests

- `GET /` → 200, `content-type` starts with `text/html`, body contains `Generate` and `Edit`
- Existing `tests/test_api.py` routes still pass
- Do not spawn a real generate from the page in unit tests

## README

Serve section: the UI is `http://<tailscale-ip>:3333/`.
