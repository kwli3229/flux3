# 10Eros Longtake segment chain

Design draft for ordinary 10Eros video checkpoints and the proposed `10eros-longtake` stack.

## Standalone shots

The ordinary `10eros-max-turbo-beta7` generation path should save an H3 latent checkpoint for each shot and return its durable `checkpoint_id` alongside the video result. A caller can decide after viewing the shot whether to use it as the root of a take. Creating a take from that shot records the existing checkpoint ID at depth 0. Checkpoint retention must outlive the in-memory generation job.

The first experiment uses a standalone shot. Capture the first-stage and refined video and audio latents, restart the worker, then verify exact reload by checkpoint ID. Measure checkpoint size and write time on that shot to inform storage policy.

## Segment ancestry

Store ancestry on the segment, not in its latent checkpoint. The only ancestry field is `parent_segment_id` (`null` for the root); do not copy a grandparent ID or ancestor list into each child. An append needs only the selected parent ID to resolve lineage. Read the parent's `checkpoint_id` for continuity; if an older reference is needed, follow the parent's own link using segment metadata without loading ancestor latent tensors.

A take starts with one root segment. Each completed continuation has one immutable parent and its own checkpoint. A branch name points to a segment. Following its parents back to the root gives the playback order in reverse. A segment's number is its depth, so two alternate versions of segment 2 have distinct IDs and may share the same parent.

Lineage depth describes history; render position is a choice for this shot. Determine available positions from the parent links and readable artifacts, not a caller-supplied segment number. A fork inherits history, not a mandatory conditioning mode.

| Render position | Available when | Inputs used |
| --- | --- | --- |
| Opening (`n=0` behavior) | At any depth | Prompt and explicit opening inputs; no ancestor conditioning. |
| Direct continuation (`n=1` behavior) | The immediate parent's checkpoint is readable | Prompt and a time-aligned video and audio latent tail from that parent. |
| History-aware (`n≥2` behavior) | Direct continuation is available and there is a grandparent | Parent latent tail, plus any selected references from the grandparent or earlier ancestors on this lineage. |

For example, a segment five links deep can choose opening for a cut without becoming a new root. Validate the chosen inputs before rendering: report a missing parent checkpoint or a missing selected reference rather than silently choosing a different position. Record the position and actual inputs in the shot source, including the checkpoint ID and overlap interval when used and the source segment and timestamp of each ancestor reference.

## Extend an existing shot: reference contract

For `A → B → C → D`, extending D always takes continuity latents and inherited render settings from D. The caller selects an existing standalone shot or Longtake result; no caller-side root registration or lineage lookup is required. `ancestor_depth` counts links back from D; D itself does not count:

| `ancestor_depth` | Eligible earlier shots for still references |
| --- | --- |
| Explicit `null` | none (disable automatic ancestor references) |
| `1` | C (one level up) |
| `2` | C, B (two levels up) |
| Omitted or `"all"` (default for job extensions) | C, B, A (consider all ancestors on this branch, within the still budget) |

Stop at the root. Use `"all"`, not `0`, for the whole branch. `preserve_parent_stills` defaults to `true`. Include D's own explicit or previously preserved input stills unless this is `false`. Do not reclassify D's automatic ancestor frames as its own stills. Newly supplied request stills are independent of both switches.

Deduplicate before allocating the nine image slots. Keep priority: new request stills, preserved parent stills, eligible root, then remaining eligible ancestors nearest first. On ancestor overflow, drop farthest non-root ancestors first, the closest non-root ancestor next, and the root last; do not reject the request merely for overflow. Never fetch a root outside the requested depth. With seven current stills and `ancestor_depth: "all"` in the example, keep A and C; with eight, keep A; with nine, keep no ancestors. D's latents do not use an image slot.

Record the actual selected inputs in workflow order in the child's source package, including their origin (new, preserved, or automatic ancestor), source shot/frame where applicable, and content identity. Replay uses this selection rather than walking the chain again.

## Append and fork

Forking at a completed segment creates a branch pointing to its existing checkpoint. Appending captures the selected parent ID when the job is submitted. Publish the child's checkpoint and segment record before advancing the branch. Advance only if the branch still points to the captured parent. If another render advanced it, retain the completed child as an alternate. Failed renders leave the branch at its last completed segment.

For example, both `opening → doorway → window` and `opening → doorway → table` share the doorway checkpoint. A continuation after `table` loads the table latent and may take a reference from `doorway`. Store the generated interval and context overlap separately so playback presents the shared motion and audio once.

## Checkpoint experiment

Preserve the complete first-stage and refined H3 video and audio latents during the experiment. Record the workflow and model versions, style settings, prompt, seed, tensor shapes and dtypes, and audio/video timing needed to interpret them. Keep the artifacts in local storage outside Git. The overlap length and the stage used for continuation are experimental parameters.

Verify exact tensor round-trip after worker restart, then render two children from the same checkpoint and inspect both joins for motion and audio continuity. At depth 2, compare the same continuation with and without a grandparent reference. Use these results to decide which checkpoint data the stack needs to retain.
