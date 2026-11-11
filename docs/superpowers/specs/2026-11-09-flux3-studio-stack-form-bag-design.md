# flux3 studio per-stack form bag

Each stack keeps its own Edit/Generate field bag (localStorage) and drop-well files (this tab). Show pins a file into a cross-stack Refs/Caption library. Edit Run still sends only the drop well. Library survives **stack load** in this tab; a hard refresh still clears images.

This spec extends `2026-11-09-flux3-studio-stack-switcher-design.md`: `applyForm` still binds schema (steps min/max, drop hint, hide/show Negative and Strength). Overlay restores a saved bag instead of always snapping to stack defaults. Show library is new.

Named stacks, family plumbing, and the header stack switcher stay (`2026-11-09-flux3-named-stacks-design.md`, `2026-11-09-flux3-sdxl-family-design.md`, `2026-11-09-flux3-studio-stack-switcher-design.md`).

## Goal

Open studio on XL, type a prompt, drop an image, Show it. Switch to Klein: XL’s prompt and drop well are saved; Klein’s bag (or its schema defaults) fills the form; Caption/Refs still list the shown file. Switch back: XL’s prompt and drop well restore. Reload: form bags come back from localStorage; drop well and library are empty until the next drop/Show.

## Stores (keyed unless noted)

- `forms[stackId]` — serializable: `prompt`, `steps`, `sizeChoice`, `sizeCustom`, `seed`, `lora`, `mode` (`edit`|`generate`), `negative_prompt` (only if that stack’s `form.negative_prompt !== null`), `strength` (only if `form.strength !== null`). Persist `localStorage` key `flux3.studio.forms.v1` as `{ v: 1, stacks: { "<id>": { ... } } }`.
- `drops[stackId]` — `File[]` for that stack’s drop well (edit payload). Memory only. Reload → `[]`.
- `library[]` — `File`s the user pressed **Show** on. Memory only, **not** keyed by stack. Caption lists this. Refs shows the last Show (or a Caption-thumb click). Edit Run does **not** read it.

## Switch (header select, or `/health` `model` ≠ select with no in-flight POST)

1. If `appliedStackId` is set, snapshot current DOM + `refFiles` into `forms[old]` / `drops[old]`; `saveForms()`.
2. GPU load as today (`POST /v1/stacks/load` on select change). Snapshot **before** the POST so a failed load keeps the old bag and drop well.
3. `applyForm(row.form)` — schema only: steps min/max, drop hint, hide/show Negative and Strength. Do **not** write stack defaults over a saved bag yet. Do **not** trim `library`.
4. Overlay `forms[new]` if present: visible fields only; clamp steps to `[min_steps, max_steps]`; size matching preset or custom; `setTab(saved mode)` (Generate still cannot omit size). Ignore bag negative/strength when `form` says `null`.
5. If no bag: leave the defaults `applyForm` just wrote (including XL prefilled negative).
6. Restore `drops[new]` into `refFiles` (or `[]`), trim to `max_edit_images`, `renderThumbs`. Caption still lists `library`.
7. Do not `clearRef()` on switch if `refFile` is still in `library`.

Same id while ready: no snapshot, no overlay.

## Show / Caption / Refs

- `showCaption`: after a successful caption (or cache hit), pin `file` into `library` if not already there; `renderCaptionList()` from `library`; `revealCaptionCol()`; keep `showRef` as today (viewer).
- Removing a drop-well thumb does **not** remove the library pin.
- Caption selectable text still appends to the **active** stack’s prompt.
- Reload: restore `forms` from localStorage; `drops` and `library` empty; Refs hidden until the next Show.

## Non-goals

- Per-job `model` on generate/edit
- Two live stacks / two DiTs
- IndexedDB / persisting Files
- Extra thumbs strip in Refs
- Schema-rendered controls / per-family HTML
- Changing JobStore, JPEG, studio columns, caption HTTP cap (10)
