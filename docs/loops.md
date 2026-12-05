# Image-to-polygon loop

`loops/img2polygon/loop.json` is the definition: a goal, constraints, and ordered cycles with stable cycle and step keys. Repetition and provider choices belong to a run, not to the definition. Each run has its own local SQLite checkpoint. Keep the referenced files too: checkpoints store references, not copies of models or images. Give every candidate a new immutable artifact path.

```sh
flux3 loop start img2polygon figure.db original.jpg 30000 --reviewer internal --worker external:terra
flux3 loop next-task figure.db
flux3 loop complete figure.db '1:support_views:choose_angles:0' angles.json
flux3 loop status figure.db
# Once no tasks remain, keep the accepted result or add two refinement passes:
flux3 loop reloop figure.db refine_polygon --count 2
```

`start`, `next-task`, `complete` and `reloop` print the pending task (`null` when done). Its `route` is an executor label; these commands do not call a model or reserve a GPU. An operator or dispatcher executes that task and submits its JSON output using the exact task ID. A timeout before submission leaves it pending. Duplicate or stale submissions are rejected. Reading a task does not exclusively claim it; use one dispatcher per run.

Output contract for `img2polygon`:

| Step | Example output |
| --- | --- |
| `choose_angles` | `{"angles":["side","rear"]}` |
| `generate_view` (once per angle) | `{"artifact":"views/side.jpg"}` |
| `judge_views` | `{"verdict":"accept","evidence":"review/views.jpg"}` |
| `measure_gap` | `{"criteria":"At 430 px tall, left shin displacement should be -14 ± 3 px."}` |
| `edit_model` | `{"artifact":"candidates/figure-v2.glb"}` |
| `judge_result` | `{"verdict":"accept","triangles":28600,"geometry_ok":true,"evidence":"review/figure-v2.json"}` |

A reviewer can submit `{"verdict":"reject","evidence":"reason or report path"}`. This records the attempt without promoting it. Rejected support views are not passed on as accepted guides. Geometry and triangle counts must be measured by the executor: the runner validates the reported fields, not mesh contents. `status` exposes the accepted artifact under `accepted.refine_polygon`. Re-looping that cycle preserves the accepted support views and resets only the current step outputs.
