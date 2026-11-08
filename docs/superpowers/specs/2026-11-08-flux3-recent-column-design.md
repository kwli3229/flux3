# flux3 recent column rows

Recent uses the same row setup as Caption: 56px thumb on the left, selectable text on the right. Text is smaller than Caption. Click the thumb to open Live. Select text to append to Prompt.

Column rail rules stay (`2026-11-07-flux3-studio-columns-design.md`). Caption column stays (`2026-11-07-flux3-caption-column-design.md`).

## Goal

`#gallery` inside `#col-recent` is a vertical list of finished jobs. Each row is **56px | text**, not wrap-chips of a 48-character prompt snippet.

## Non-goals

- New HTTP routes
- Change Caption, Queue, Live, or the rail
- Persist jobs across serve restart
- Auto-caption Recent images
- Click the whole row to open Live
- 48-character prompt clip

## List payload

`GET /v1/jobs` list items already include `prompt`, `status`, and `result: null` (no image bytes). Add `revised_prompt`:

- Succeeded: the pup string from that job’s result (`data[0].revised_prompt`)
- Otherwise: `null`

Detail `GET /v1/jobs/{id}` is unchanged. `result` on list items stays `null`.

## Rows

One `<li>` per finished job (succeeded, failed, cancelled — same membership as today).

**Thumb (56px):**

- Succeeded: `<img src="/v1/jobs/{id}/jpeg">`. Click opens Live (`openJob`), same as today.
- Failed/cancelled: empty 56px slot (dark fill, no image). No click-to-open.

**Text (readonly, smaller than Caption — about 0.75rem):**

1. Original `prompt` (always, full text)
2. `revised_prompt` under it when the job succeeded and that string is non-empty
3. Failed/cancelled: prompt plus a short status suffix (`failed` / `cancelled`)

Select a span in either text field; `mouseup` with a non-empty selection appends that substring to `#prompt`. If Prompt already has text, insert a newline first. Empty selection does nothing.

The current job still gets a highlight class. Thumb click does not append. Text mouseup does not open Live.

## Tests

String contracts and FakeEngine list JSON. No GPU.

- `to_list_item` / `GET /v1/jobs` includes `revised_prompt` on succeeded jobs, `null` otherwise, still no `b64_json`
- Gallery JS builds jpeg `src`, `mouseup`, and does not use the 48-character clip
- CSS: gallery row is 56px | 1fr; gallery text smaller than Caption textarea

## Files

- `src/flux3/jobs.py`
- `src/flux3/static/app.js`
- `src/flux3/static/style.css`
- `tests/test_jobs.py`
- `tests/test_api.py`
