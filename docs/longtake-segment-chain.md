# 10Eros Longtake segment chain

Design draft for ordinary 10Eros video checkpoints and the proposed `10eros-longtake` stack.

## Standalone shots

The ordinary `10eros-max-turbo-beta7` generation path should save an H3 latent checkpoint for each shot and return its durable `checkpoint_id` alongside the video result. A caller can decide after viewing the shot whether to use it as the root of a take. Creating a take from that shot records the existing checkpoint ID at depth 0. Checkpoint retention must outlive the in-memory generation job.

The first experiment uses a standalone shot. Capture the first-stage and refined video and audio latents, restart the worker, then verify exact reload by checkpoint ID. Measure checkpoint size and write time on that shot to inform storage policy.

## Segment ancestry

Store ancestry on the segment, not in its latent checkpoint. The only ancestry field is `parent_segment_id` (`null` for the root); do not copy a grandparent ID or ancestor list into each child. An append needs only the selected parent ID to resolve lineage. Read the parent's `checkpoint_id` for continuity; if an older reference is needed, follow the parent's own link using segment metadata without loading ancestor latent tensors.

A take starts with one root segment. Each completed continuation has one immutable parent and its own checkpoint. A branch name points to a segment. Following its parents back to the root gives the playback order in reverse. A segment's number is its depth, so two alternate versions of segment 2 have distinct IDs and may share the same parent.

| Depth | Continuation inputs |
| --- | --- |
| 0 | Opening prompt and optional opening inputs. Save the resulting H3 checkpoint. |
| 1 | Prompt and a time-aligned video and audio latent tail from the parent. |
| 2 and later | Same parent inputs, plus optional references selected from the parent's parent. Record the source segment and timestamp of each reference. |

## Append and fork

Forking at a completed segment creates a branch pointing to its existing checkpoint. Appending captures the selected parent ID when the job is submitted. Publish the child's checkpoint and segment record before advancing the branch. Advance only if the branch still points to the captured parent. If another render advanced it, retain the completed child as an alternate. Failed renders leave the branch at its last completed segment.

For example, both `opening → doorway → window` and `opening → doorway → table` share the doorway checkpoint. A continuation after `table` loads the table latent and may take a reference from `doorway`. Store the generated interval and context overlap separately so playback presents the shared motion and audio once.

## Checkpoint experiment

Preserve the complete first-stage and refined H3 video and audio latents during the experiment. Record the workflow and model versions, style settings, prompt, seed, tensor shapes and dtypes, and audio/video timing needed to interpret them. Keep the artifacts in local storage outside Git. The overlap length and the stage used for continuation are experimental parameters.

Verify exact tensor round-trip after worker restart, then render two children from the same checkpoint and inspect both joins for motion and audio continuity. At depth 2, compare the same continuation with and without a grandparent reference. Use these results to decide which checkpoint data the stack needs to retain.
