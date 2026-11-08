# flux3 row expand / shrink

Each Recent and Caption row has a chevron that expands the text to fit, or shrinks it to one line. Default is collapsed.

Row layout, select-append, and thumb-click Live stay (`2026-11-08-flux3-recent-column-design.md`, `2026-11-07-flux3-caption-column-design.md`).

## Goal

Long prompts and captions no longer force tall rows. A per-row toggle opens one job or caption at a time.

## Non-goals

- Expand-all header control
- Persist expanded rows across reload or `localStorage`
- New HTTP routes or Python changes
- Queue, Live, or rail changes
- Change select-append or thumb-click Live

## Chevron

Each `#gallery li` and `#caption-list li` is **56px | text | chevron**.

- Collapsed: `▾` (`aria-expanded="false"`, label expand)
- Expanded: `▴` (`aria-expanded="true"`, label shrink)

`type="button"`. `click` toggles that row only and `stopPropagation` so it never opens Live and never appends to Prompt.

## Collapsed (default)

One truncated line of the original prompt (Recent) or caption (Caption). `white-space: nowrap`, ellipsis, no vertical resize.

Revised prompt is not shown.

## Expanded

Textarea grows to fit its content (`height` from `scrollHeight`). Recent also shows `revised_prompt` under the original prompt when that string is non-empty. Select-append still works on the visible fields.

Rows can mix: some expanded, some collapsed.

## State

RAM only:

- Recent: `Set` of job ids
- Caption: `WeakSet` of `File` objects

Reload starts collapsed. When `renderLists` or `renderCaptionList` rebuilds, apply `.expanded` from the Set so an open row stays open. `_jobsSnap` poll-skip stays.

Chevron `click` adds/removes the id or File, then re-renders that list.

## Tests

String contracts, no GPU.

- JS: expand `Set` / `WeakSet`, `stopPropagation` on the chevron, `"expanded"`, `scrollHeight`
- CSS: gallery and caption-list `56px 1fr auto`; collapsed nowrap/ellipsis; `.expanded` present
- `slice(0, 48)` still absent; Caption overlay still absent

## Files

- `src/flux3/static/app.js`
- `src/flux3/static/style.css`
- `tests/test_api.py`
