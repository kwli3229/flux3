# 10Eros Longtake segment chain

Design draft for the proposed `10eros-longtake` stack.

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
