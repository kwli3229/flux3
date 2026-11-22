# Extend a generated video job

Load `10eros-max-turbo-beta7`, then `POST /v1/jobs/{parent_job_id}/extend` for a completed 10Eros video with a source and checkpoint. Send only the **new instruction** as `prompt`. Both render stages receive the immediate parent's own instruction as previous-shot context and the new instruction as what happens next, without a cut. For an original shot the context is its standalone prompt; for an API extension it is its saved `longtake.extension_prompt`, not the accumulated render prompt. The child's source retains the effective prompt, parent source ID and separate new instruction.

```json
{"prompt":"Reveal a heron on the right bank.", "video_frames":73, "overlap_frames":39}
```

Alternatively POST multipart with the same fields and repeated `ref_image` file parts (new stills first). `preserve_parent_stills` defaults to true. Omitted `ancestor_depth` means `"all"`; explicit `null` (multipart: `null`) disables automatic ancestor images. `1`/`2` limit the lookup to that many parent links. The default child is 73 frames including a 22-frame overlap; 39 and 56 frames are also supported. New subject descriptions are best written as directions for the continuation, not revisions to footage already rendered.

Follow the `202` response's `Location` to poll the child job. Success includes its parent job ID and a result with source/checkpoint IDs, raw frame count, overlap and added frames. `GET /v1/jobs/{child_id}/video` serves the raw child, not a stitched take. Completed extendable jobs created under this version can be looked up and extended by ID after job expiry or a restart. The jobs list is still the in-memory queue/history. Earlier expired job IDs are not retroactively indexed.

Rendering uses the shared job queue. The engine temporarily releases the normal 10Eros Comfy process while rendering the continuation in its private patched worker, then restores the normal stack. Studio has no new controls in this change.
