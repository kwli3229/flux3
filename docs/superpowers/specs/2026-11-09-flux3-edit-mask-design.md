# flux3 edit mask (inpaint image 1)

Studio paints a mask on the first dropped edit image. `POST /v1/images/edits` accepts that mask. The engine sends it to sd.cpp with `init_image` of image 1.

This supersedes the hard 400 on edit `mask` in `2026-11-04-flux3-cli-api-design.md`. Caption `mask` stays 400. Generate has no mask. CLI `--mask` is out of this slice.

`2026-11-09-flux3-sdxl-family-design.md` listed “inpainting mask” as a non-goal. This spec is that feature, for every stack.

## Goal

Drop image 1, open **Mask** on that thumb, paint the region to change, Run. Unpainted pixels stay from image 1. Empty canvas = today’s full edit (no `mask` field).

## Non-goals

- CLI `--mask`
- IndexedDB / persisting the canvas across reload
- Caption or generate mask
- Flattening paint onto the RGB image instead of real inpaint
- Extra thumbs strip in Refs
- Per-job `model`
- `uv sync`

## Studio

First drop-well thumb gets a **Mask** button (disabled until image 1 exists). It opens a layered popup over image 1.

Toolbar, icons, left to right:

- Left: brush, invert
- Middle: black, white, grey, red (overlay brush colors only)
- Right: erase, clear

Pen size: a slider next to brush; mouse wheel over the canvas also changes size.

Invert default **off** = paint to inpaint. On = paint to keep (`inpainting_mask_invert`).

Clear wipes the canvas without closing. Erase removes paint under the pen. Done keeps the canvas in memory; first thumb shows a badge if any paint exists. Cancel / ✕ discards edits since this open; the previous canvas stays.

Canvas lifetime matches that stack’s drop well (`drops[0]`): stack switch restores image 1 + mask; replacing or removing image 1 clears the mask; reload clears it.

On edit Run: if the canvas has any paint, append form `mask` (PNG) and `inpainting_mask_invert`. All-clear / never painted → omit both (or omit `mask` and send invert unused). Size omit and first-drop autosize unchanged.

PNG: same pixel size as image 1 (native file size, not the rounded autosize WxH unless the user also set size). RGB white = painted, black = unpainted. Overlay colors do not appear in the PNG. Alpha unused.

## API

`POST /v1/images/edits`:

- `mask` optional, one image file
- `inpainting_mask_invert` optional bool, default false

400:

- `mask` on generate JSON or caption form (`param=mask`)
- mask and no image
- more than one mask file
- unreadable mask image

JobStore / `Engine.edit` gain `mask: Image.Image | None` and `inpainting_mask_invert: bool`.

## Engine

When `mask` is set:

- `init_image` = PNG of image 1 (all families)
- `mask` = PNG b64 of the mask
- `inpainting_mask_invert` as given
- `strength` as today (XL default 0.75; Klein img2img only because of the mask)

Klein extra refs still go in `ref_images` (including image 1, as now). XL with no extras: `init_image` + `mask` only.

When `mask` is omitted: today’s path (Klein `ref_images` only; XL `init_image` of image 1).

## Tests

- Existing `test_edit_rejects_mask` becomes accept; new 400s for generate/caption/no-image/unreadable
- FakeEngine records `mask` and invert
- `SdClient`: body has `mask` + invert when set; Klein extras still `ref_images`
- JS source-string: Mask button, invert, color swatches, pen size, `inpainting_mask_invert`
- Browser-check after implement: paint, invert, Run, empty canvas omits mask
