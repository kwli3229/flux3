# flux3 studio four columns + icon rail

Replace the two-column studio with a left icon rail and four equal-width panes. Toggle off hides a pane. Toggle on docks it as the last (rightmost) column.

This supersedes the “form ~38% / result 1fr” split in the studio UI spec. Edit/Generate, queue, recent, live result, caption helper, and jobs polling stay.

## Goal

```
[rail] [ Edit/Gen ] [ Queue ] [ Recent ] [ Live ]
```

Default visible order: **Edit · Queue · Recent · Live**. Rail is always visible. Visible panes share width equally.

## Non-goals

- New HTTP routes
- Drag-reorder columns
- Persist jobs across serve restart
- Change caption-card, show helper, or generate/edit API
- Collapse the rail itself

## Rail

36px column on the left. Four icon buttons, top to bottom:

| Icon | Title | Pane |
|---|---|---|
| picture | Jobs | `#col-live` (`data-col="live"`) |
| pencil | Edit | `#col-edit` |
| list | Queue | `#col-queue` |
| clock | Recent | `#col-recent` |

Inline SVG (stroke icons, 16px), same chrome as the rest of the studio. `title` (and `aria-label`) is the English name. On = warm fill (`#1e2128` background, `#c4b5a0` stroke). Off = muted (`#9aa0a8`).

Click toggles that pane:

- **Off:** remove it from the visible order. It disappears. Remaining panes stay `1fr` each.
- **On:** append it as the **last** column on the right (not back to its default slot).
- Every pane can hide, including the last one. An empty saved list reloads as the default.

Rail icon order never changes.

## Columns

`main.studio` is `grid-template-columns: 36px 1fr`. The `1fr` is an inner grid of N equal columns, N = visible panes.

- **Edit** (`#col-edit`): existing tabs, form, status, error. Caption **show** stays here.
- **Queue** (`#col-queue`): heading + `#queue`
- **Recent** (`#col-recent`): heading + `#gallery`
- **Jobs** (`#col-live`): heading Jobs; `#result` figure (image, revised prompt, jpg/png). Empty until a job succeeds or a Recent item is opened.

Hidden panes use `hidden` (not `display:none` via a class that fights `[hidden]`).

## Persistence

`localStorage` key `flux3.studio.columns`: JSON array of visible pane ids in left-to-right order, e.g. `["edit","recent","live","queue"]`.

On load: if the value is a non-empty array of known ids, use it. Else default `["edit","queue","recent","live"]`. Unknown ids ignored. Duplicates dropped.

## Narrow viewport

Keep the rail + equal columns. Page may scroll horizontally. Do not stack into one column (that fights the rail).

## Tests

String contracts on static files (existing studio style). FakeEngine, no GPU.

- HTML has `#rail` with four `title`s Live/Edit/Queue/Recent, and `#col-live` `#col-edit` `#col-queue` `#col-recent`
- CSS: `.studio` is 36px + 1fr; `.studio-cols` uses `1fr`
- JS: `localStorage` key `flux3.studio.columns`; toggle off removes; toggle on appends last; last visible pane cannot be hidden

## Files

- `src/flux3/static/index.html`
- `src/flux3/static/style.css`
- `src/flux3/static/app.js`
- `tests/test_api.py`
