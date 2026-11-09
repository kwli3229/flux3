# flux3 studio stack switcher

Studio header switches the live GPU stack (`POST /v1/stacks/load`). The Edit form binds to that stack’s `form` object, not a hardcoded Klein vs XL branch.

This spec supersedes two non-goals in `2026-11-09-flux3-sdxl-family-design.md`: the studio stack picker, and studio size/steps following the loaded stack. CLI `--size` default stays `1024x1024`.

Named stacks and family plumbing stay (`2026-11-09-flux3-named-stacks-design.md`, `2026-11-09-flux3-sdxl-family-design.md`).

## Goal

Open studio, pick `cyberrealistic-xl-v10-dmd2` in the header, wait until health is `ok`, and Run with that stack’s steps, size, drop cap, negative, and (on Edit) strength. Pick `flux-3-klein` and the extra fields hide.

## Non-goals

- Per-job `model` on generate/edit (body still omits `model`)
- Two live stacks / two DiTs
- Read-only cfg / sampling_method in the form
- Changing JobStore, JPEG, studio columns, or caption `MAX_EDIT_IMAGES`
- `uv sync`
- A JS test harness

## `GET /v1/models` `form`

Each row already has `id`, `object`, `owned_by`, `loaded`, `family`. Add `form`:

```json
{
  "min_steps": 8,
  "max_steps": 12,
  "default_steps": 8,
  "default_size": "1024x1024",
  "max_edit_images": 1,
  "negative_prompt": "worst quality, low quality, blurry, deformed, extra fingers, watermark, logo",
  "strength": 0.75
}
```

Helper `stack_form(stack) -> dict` next to `Stack`. Values come from that stack’s `limits` and `sd.negative_prompt`. `negative_prompt` and `strength` are JSON `null` when `family == "klein"` (API rejects both). Otherwise `negative_prompt` is the stack string (may be empty) and `strength` is `0.75` (same default `SdClient` uses for img2img when the request omits it). All `form` keys are always present.

Klein: steps 4–16 default 16, size `1024x1024`, `max_edit_images` 10, both extra fields `null`.

`flux3 stacks` still prints only `id` plus `(loaded)`. Extra JSON is additive.

## Header

Right cluster: `<select id="stack">` then `#health`. Health text is only `ok` / `loading` / `down`. The model id leaves the health span.

Options are every row `id`. Selected option is the `loaded` row on first fetch and after a successful load.

Native `<select>`, styled to the studio chrome.

## Switch

On `change`, if the value differs from the last applied stack id:

1. Disable the select (no second POST) and Run.
2. `POST /v1/stacks/load` with `{ "id": chosen }`. Browser fetch waits; the route already blocks on `engine.switch`.
3. Poll `/health` about once a second while that POST is in flight.
4. 200 → refetch `/v1/models`, apply that row’s `form`, re-enable the select.
5. Error → show the API error message, re-enable the select, leave the form as-is.

Same id while ready is already a no-op 200. Do not POST when the select has not changed.

Select stays enabled when health is `loading` or `down` and no switch POST is in flight, so a failed `engine.close()` can be retried. Run is enabled only when health is `ok`.

An in-flight job can still finish: `switch` sets `_ready = false` then waits on the GPU lock. New generate/edit/caption 503 until ready. Studio already maps 503 to “model is still loading.”

## Form bind

Keep a live `form` object in `app.js`. `applyForm(form)`:

- Steps `min` / `max` / `value` ← `min_steps` / `max_steps` / `default_steps`
- Size snaps to `default_size` (matching preset if one exists, else custom). Generate still cannot omit size; `setTab("generate")` snaps omit to `form.default_size` instead of a hardcoded `1024x1024`
- Drop hint and the client file cap ← `max_edit_images`. Trim `refFiles` down to that cap. Caption column still allows up to `MAX_EDIT_IMAGES` (10) on its own endpoint
- Negative: hide when `negative_prompt === null`. Else show a textarea prefilled with the string. Empty string is a real empty negative
- Strength: hide when `strength === null`. Else show on Edit only (`#strength-wrap` hidden on Generate), `min=0` `max=1`, value `0.75`

On first page load, `GET /v1/models` and apply the loaded row’s `form` (no POST).

If `/health` is 200 and `json.model` differs from the select, and no switch POST is in flight, refetch models and apply that row (CLI switched the stack). Do not POST.

## Requests

Generate JSON still omits `model`. Include `negative_prompt` only when the negative control is visible (including empty string). Include `strength` on edit only when the strength control is visible, using the input value.

Edit submit cap uses `form.max_edit_images`, not hardcoded 10.

## Tests

Pytest / FakeEngine, extend `GET /v1/models`:

- Every row has a `form` object with the keys above
- Klein row: 4–16 default 16, `1024x1024`, 10 images, `negative_prompt` and `strength` `null`
- XL row: 8–12 default 8, `1024x1024`, 1 image, `negative_prompt` equals the toml string, `strength` is `0.75`

No JS unit tests. After implement, browser-check: XL already loaded → form; switch to Klein → fields hide, steps/size snap; switch back; Run generate; 503 still shows “model is still loading.”
