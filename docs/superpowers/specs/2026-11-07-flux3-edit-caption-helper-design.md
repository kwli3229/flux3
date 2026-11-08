# flux3 edit caption helper

Optional per-thumb helper on the Edit tab. Show opens a card with that photo’s pup caption. Append adds a text selection to Prompt. Right-click dismisses the card. Run does not require this.

## Goal

Each Edit thumbnail has a **show** control. Click it to caption that one image via `POST /v1/images/captions` (no prompt field). A card pops over the studio with the caption in a selectable text box. **Append** writes the selection into Prompt. Right-click on the card closes it and does not append.

## Non-goals

- Generate tab
- Auto-caption on drop
- Caption required before Run
- Per-thumb caption of all refs in one request
- Close button, Escape-to-close, click-outside-to-close
- Clipboard copy button
- Persist captions across reload
- New HTTP routes

## Thumbs

`renderThumbs` keeps × (remove). Add a second control labeled `show` (type=button). It does not submit the form.

Show is disabled while that file’s caption request is in flight. Removing a ref (×) drops its cached caption.

Zero refs: no card, no request.

## Card

One card in `index.html` (hidden until Show). Same studio chrome as the rest of the page.

- Selectable caption: `<textarea>` (or equivalent) so the user can highlight a span
- **Append** button
- No Close button

Show for a file:

1. If that file already has a cached caption, open the card with it (no pup call)
2. Else POST `FormData` with that one file as `image` to `/v1/images/captions`, no `prompt`
3. On 200, cache `json.text` on that file, put it in the textarea, show the card
4. On 503, `showError("model is still loading")` and do not open the card
5. On other errors, `showError` with the API message (same pattern as Run) and do not open the card

## Append

Read the textarea selection.

- If `selectionStart !== selectionEnd`, append that substring
- Else append the whole caption
- If Prompt already has text, insert a newline before the appended span
- Do not close the card
- Do not start an edit job

## Dismiss

`contextmenu` on the card: `preventDefault()`, hide the card. Right-click does not append. Left-click and Append do not dismiss.

## Tests

FakeEngine, no GPU. String/DOM-contract tests on static files (same style as existing studio JS tests).

- HTML has the card, caption textarea, Append, and no Close control
- `app.js` POSTs `/v1/images/captions`, uses `show`, caches caption, Append uses selection or full text, `contextmenu` hides the card
- Generate tab still hides `#edit-files` (show lives inside it)

## Files

- `src/flux3/static/index.html`
- `src/flux3/static/app.js`
- `src/flux3/static/style.css`
- `tests/test_api.py`
