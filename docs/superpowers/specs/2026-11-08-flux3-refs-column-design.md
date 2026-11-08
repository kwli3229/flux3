# flux3 Refs column

Live stays jobs. A new **Refs** pane shows a captioned source file when you click its Caption thumb: large image, caption text under it.

Column rail rules stay (`2026-11-07-flux3-studio-columns-design.md`). Caption column stays (`2026-11-07-flux3-caption-column-design.md`).

## Goal

```
[rail] [ Edit ] [ Queue ] [ Recent ] [ Live ] [ Refs ]
```

Click a Caption thumb → Refs shows that `File`. Live is unchanged.

## Non-goals

- New HTTP routes or Python changes
- Caption thumb updating Live
- Download of the original file
- Persist which ref is open across reload
- Drag-reorder columns

## Rail

Icon after Caption (two stacked frames). `title` / `aria-label` **Refs**. Toggle like the other panes: off hides, on docks last. Every pane can hide, including the last one.

Rail order: Caption, Refs, Edit, Jobs, Recent, Queue.

## Columns

`COL_IDS` is `["caption","refs","edit","live","recent","queue"]`. `DEFAULT_COLS` is `["refs","edit","live","recent","queue"]`. Caption stays off until **show**. The Live pane title is **Jobs**; `data-col` stays `"live"`.

`#col-refs`: heading **Refs**, then a `<figure>` (hidden until a thumb click) with `<img>` and `<figcaption>`. Empty until the first Caption thumb click.

On load: `flux3.studio.columns` is a list of known ids. Unknown ids ignored. If `"refs"` is missing from a saved list, it stays hidden (same as Caption). Default includes Refs.

Equal `1fr` among visible panes.

## Click

Caption list thumb (`<img>`) is clickable. Click:

1. Revoke the previous Refs object-URL if any
2. Set Refs `<img>` to `URL.createObjectURL(file)`
3. Set figcaption to that file’s cached caption text
4. Unhide the figure

Select-append and chevron on the Caption row stay. Thumb click does not append and does not expand.

× on an Edit thumb: if Refs is showing that `File`, hide the figure and revoke the object-URL.

## Tests

String contracts, no GPU.

- HTML: `#col-refs`, `data-col="refs"`, Caption rail still present
- JS: `COL_IDS` includes `"refs"`; `DEFAULT_COLS` includes `"refs"` and not `"caption"`; toggle does not skip `"refs"`; Caption thumb `click` fills Refs; × clears Refs
- CSS: Refs image `max-width: 100%` like Live

## Files

- `src/flux3/static/index.html`
- `src/flux3/static/style.css`
- `src/flux3/static/app.js`
- `tests/test_api.py`
