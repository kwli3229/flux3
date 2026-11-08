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
- Hide Refs

## Rail

Icon after Caption (two stacked frames). `title` / `aria-label` **Refs**. Always `on` / `aria-pressed="true"`. Click is a no-op (cannot hide Refs).

Rail order: Live, Edit, Queue, Recent, Caption, Refs.

## Columns

`COL_IDS` includes `"refs"`. `DEFAULT_COLS` is `["edit","queue","recent","live","refs"]`. Caption stays off until **show**.

`#col-refs`: heading **Refs**, then a `<figure>` (hidden until a thumb click) with `<img>` and `<figcaption>`. Empty until the first Caption thumb click.

On load: after reading `flux3.studio.columns`, if `"refs"` is missing, append it. Unknown ids still ignored. Toggle still cannot remove `"refs"`. Other panes still hide/show and dock last. Last remaining *other* pane can hide because Refs remains.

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
- JS: `COL_IDS` includes `"refs"`; `DEFAULT_COLS` includes `"refs"` and not `"caption"`; toggle skips `"refs"`; Caption thumb `click` fills Refs; × clears Refs
- CSS: Refs image `max-width: 100%` like Live

## Files

- `src/flux3/static/index.html`
- `src/flux3/static/style.css`
- `src/flux3/static/app.js`
- `tests/test_api.py`
