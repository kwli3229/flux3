# flux3 dated download filenames

Studio downloads and job image `Content-Disposition` filenames use a date prefix plus a short job id. CLI `-o` is unchanged. This supersedes the `flux3.jpg` / `flux3.png` filenames in the JPEG sidecar spec.

## Goal

```text
26Y11M07-job_ef0dab65.jpg
26Y11M07-job_ef0dab65.png
```

Pattern: `{yy}Y{mm}M{dd}-{job_id[:12]}.{jpg|png}`

Example: job `job_ef0dab65187c44b0b78e494bd3724242` created 2026-11-07 (serve host local date) → stem `26Y11M07-job_ef0dab65`.

## Non-goals

- CLI default `-o` / user-supplied `-o`
- Prompt text in the filename
- Persist files to disk on the server
- Change job ids
- UTC vs local toggle
- Rename files already saved on the user's machine

## Stem helper

One function `filename_stem(job_id: str, created: int) -> str` in `src/flux3/filenames.py`.

- `created` is the job unix timestamp (`Job.created`)
- Calendar date is **serve host local time** (`datetime.fromtimestamp(created)`)
- Format: `f"{dt:%y}Y{dt:%m}M{dt:%d}-{job_id[:12]}"`
- If `job_id` is shorter than 12 characters, use the whole id
- No extra constants beyond the 12-character slice

`JobStore.to_dict` (and therefore list items) includes `filename_stem` on every job, any status. It is derived, not stored.

## HTTP

`GET /v1/jobs/{id}` JSON gains `filename_stem` next to `id` / `created`.

Succeeded image routes keep the same bodies and `Content-Type`. Filenames change:

| Route | Content-Disposition |
|---|---|
| `GET /v1/jobs/{id}/jpeg` | `inline; filename="{stem}.jpg"` |
| `GET /v1/jobs/{id}/png` | `attachment; filename="{stem}.png"` |

Curl examples that pass `-o fox.jpg` still work. Browsers and `curl -OJ` pick up the dated name.

## Studio

`showImage` / `openJob` set:

- `download-jpeg` `download` attribute → `{filename_stem}.jpg`
- `download-png` `download` attribute → `{filename_stem}.png`

Hrefs stay `/v1/jobs/{id}/jpeg` and `/png`. Visible link text stays short (`download jpg` / `png`); the `download` attribute is the saved name.

`waitJob` must expose `filename_stem` from the job JSON (not only `result`) so a just-finished generate/edit can set the attribute without a second fetch.

## Tests

FakeEngine, no GPU. Pin `TZ=UTC` in the helper unit test so the date string is stable.

- With `TZ=UTC` and `created=1794009600` (2026-11-07 00:00:00 UTC): `filename_stem("job_ef0dab65187c44b0b78e494bd3724242", 1794009600) == "26Y11M07-job_ef0dab65"`
- Succeeded job JSON has `filename_stem` matching the helper
- `GET .../jpeg` `content-disposition` contains `{stem}.jpg`
- `GET .../png` `content-disposition` contains `{stem}.png`
- Static JS sets `download` from `filename_stem` (`.jpg` / `.png`); it does not hardcode `flux3.jpg` / `flux3.png` as the saved name

## Files

- `src/flux3/filenames.py` — `filename_stem`
- `src/flux3/jobs.py` — `filename_stem` on `to_dict`
- `src/flux3/api.py` — Content-Disposition on `/jpeg` and `/png`
- `src/flux3/static/index.html`, `app.js`
- `tests/test_filenames.py`, `tests/test_api.py`, `tests/test_jobs.py`
