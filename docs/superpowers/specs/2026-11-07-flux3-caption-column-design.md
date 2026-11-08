# flux3 caption column

Replace the overlay caption card with a fifth studio column. Thumbnail on the left, pup caption on the right. Select text to append to Prompt. Less fancy: no popup, no chrome-click, no right-click dismiss.

This supersedes `2026-11-07-flux3-edit-caption-helper-design.md` for the card interaction. **show** on Edit thumbs and `POST /v1/images/captions` stay. Column rail rules stay (`2026-11-07-flux3-studio-columns-design.md`).

## Goal

Caption is `#col-caption`. Rail icon (speech bubble) sits after clock, `title`/`aria-label` **Caption**. Default visible order is still Edit · Queue · Recent · Live (caption off). **show** on a thumb captions that file and, if the pane is hidden, docks Caption last (same as toggling it on).

Each captioned ref still in `refFiles` is a row: 56px thumb | selectable text.

## Non-goals

- Auto-caption on drop
- Caption required before Run
- Overlay card, Append button, Close button, chrome-click, right-click dismiss
- New HTTP routes
- Persist caption text across reload (column order still uses `flux3.studio.columns`)

## Show

Same **show** control under each Edit thumb. POST `/v1/images/captions` with that one file, no prompt. Cache on the `File`. 503 / errors still use `showError`; do not open/dock Caption on error.

On 200: store text, render the column, if Caption is hidden then `visibleCols.push("caption")` and `applyCols()`. If already visible, do not reorder.

× on a thumb drops that file’s cache and row. Empty column can stay visible.

Generate tab still hides `#edit-files`. Caption column can stay up.

## Rows

`#caption-list` inside `#col-caption`. One `<li>` per captioned file:

- `<img>` object-URL of the file
- `<textarea readonly>` (or equivalent) with the caption

Select a span; `mouseup` with a non-empty selection appends that substring to `#prompt`. If Prompt already has text, insert a newline first. Empty selection does nothing (does not append all).

## Rail

`COL_IDS` includes `"caption"`. Default array does not. Last remaining pane still cannot be hidden. Icon order: Live, Edit, Queue, Recent, Caption.

## Tests

String contracts, FakeEngine, no GPU.

- HTML has `#col-caption`, `#caption-list`, rail `title="Caption"`; no `#caption-card`
- JS POSTs `/v1/images/captions`, `mouseup` appends selection, `visibleCols.push("caption")` on first successful show
- CSS: caption row is thumb + text (grid or flex), not `#caption-card`

## Files

- `src/flux3/static/index.html`
- `src/flux3/static/style.css`
- `src/flux3/static/app.js`
- `tests/test_api.py`
