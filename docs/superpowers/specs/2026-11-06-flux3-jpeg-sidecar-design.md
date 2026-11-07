# flux3 JPEG sidecar

Add a light JPEG file next to the PNG master. OpenAI generate/edit JSON stays PNG. Job sub-routes return raw image bytes.

## Goal

```bash
# unchanged: OpenAI job JSON, PNG in b64_json
curl -s http://$TS:3333/v1/jobs/$ID

# sidecar
curl -o flux3.jpg http://$TS:3333/v1/jobs/$ID/jpeg

# lossless master as a file
curl -o flux3.png http://$TS:3333/v1/jobs/$ID/png
```

Studio **shows JPEG** in the result pane and as the main download (`flux3.jpg`). PNG is a secondary link for the lossless master (edit pass 2, curl).

## Non-goals

- Change `POST /v1/images/generations` or `/edits`
- `output_format` on the request body
- Store JPEG in `JobStore` or on disk
- WebP
- CLI auto-writing a sibling `.jpg` from `-o`
- Persist jobs across restart
- Replace `b64_json` PNG in `GET /v1/jobs/{id}`
- Strip `b64_json` from job JSON (OpenAI poll still includes PNG)

## Constant

Pin in `src/flux3/constants.py`:

| Name | Value |
|---|---|
| `JPEG_QUALITY` | 85 |

## HTTP

| Request | Success | Body |
|---|---|---|
| `GET /v1/jobs/{id}` | 200 | unchanged job JSON; succeeded jobs still have PNG `b64_json` and `output_format: png` |
| `GET /v1/jobs/{id}/jpeg` | 200 | raw JPEG bytes |
| `GET /v1/jobs/{id}/png` | 200 | raw PNG bytes (the stored master) |

Register `/jpeg` and `/png` next to the existing `{job_id}` routes. List `GET /v1/jobs` stays metadata-only (no image).

### `GET /v1/jobs/{id}/jpeg` success

- `Content-Type: image/jpeg`
- `Content-Disposition: inline; filename="flux3.jpg"`
- Body: JPEG encoded **on the fly** from the stored PNG with Pillow: RGB, quality `JPEG_QUALITY` (85), `optimize=True`
- Do not keep the JPEG in the job record

### `GET /v1/jobs/{id}/png` success

- `Content-Type: image/png`
- `Content-Disposition: attachment; filename="flux3.png"`
- Body: the stored PNG bytes, unchanged

### Errors (JSON OpenAI envelope, same as other job routes)

| Case | Status | Message |
|---|---|---|
| unknown id or TTL expired | 404 | `job not found` (`ServerError`) |
| job exists but `status` is not `succeeded` | 409 | `job has no image` (`ServerError`) |
| succeeded but `result` PNG missing/corrupt | 500 | `job image is not a png` (`ServerError`) |

Queued, running, failed, and cancelled all use 409 on both `/jpeg` and `/png`. Do not encode a JPEG from a failed job.

## Encode helper

One function in `flux3/jpeg.py`: `png_to_jpeg(png_bytes) -> jpeg_bytes`. Used only by the `/jpeg` route. Unit-test it without FastAPI: JPEG magic `\xff\xd8\xff`, smaller than a compressible PNG of the same RGB image.

## Studio

Result pane is JPEG.

- `<img>` `src` = `/v1/jobs/${id}/jpeg` (browser loads the light sidecar, not a PNG blob)
- Main download: `<a id="download-jpeg" download="flux3.jpg">download flux3.jpg</a>` same href
- Secondary: `<a id="download-png" download="flux3.png">png</a>` href `/v1/jobs/${id}/png`

`showImage` / `openJob` stop creating an object URL from `b64_json`. They set the two hrefs and the img src from the job id. `revised_prompt` still comes from the job JSON. Revoke any previous blob URL.

Gallery click uses the same path. No extra poll.

## CLI, README, start.sh

CLI still writes PNG only. README and `start.sh api` add the curl JPEG example next to the existing job poll example.

## Tests

FakeEngine, no GPU, no JS harness.

- Succeeded job: `GET /v1/jobs/{id}/jpeg` → 200, `content-type` starts with `image/jpeg`, body starts with `\xff\xd8\xff`, `content-disposition` contains `flux3.jpg`
- Same job `GET /v1/jobs/{id}/png` → 200, `content-type` starts with `image/png`, body is the stored PNG
- Same job `GET /v1/jobs/{id}` still has PNG `b64_json` and `output_format == "png"`
- Unknown id → 404 JSON envelope
- Queued (or running/failed) → 409 JSON envelope, message `job has no image` (both `/jpeg` and `/png`)
- Static HTML: `download-jpeg` / `flux3.jpg` is the main link; `download-png` / `png` is the secondary link
- Static JS does not use `data:image/png;base64` for the result `<img>`

## Files

- `src/flux3/constants.py` — `JPEG_QUALITY`
- `src/flux3/jpeg.py` — `png_to_jpeg`
- `src/flux3/api.py` — `GET /v1/jobs/{job_id}/jpeg` and `/png`
- `src/flux3/static/index.html`, `app.js`
- `tests/test_jpeg.py`, `tests/test_api.py`
- `README.md`, `start.sh`
