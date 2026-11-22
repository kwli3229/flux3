# Local Longtake segment backend

From this branch, use its `src` on PYTHONPATH, the Flux3 API Python, and `FLUX3_COMFY_ROOT` pointing to the configured 10Eros Comfy installation. A standalone 10Eros source with both stage captures becomes a root without a render:

```
python -m flux3.longtake root SOURCE_ID
python -m flux3.longtake append ROOT_SEGMENT_ID 'Continue walking along the boardwalk.' --seed 101
python -m flux3.longtake append CHILD_SEGMENT_ID 'Continue the same stride.' --ref ROOT_SEGMENT_ID --frame 24
python -m flux3.longtake show SEGMENT_ID
```

Appending twice to the same parent creates siblings. Each append starts its own loopback Comfy worker with a temporary copy of the patched upscale nodes. It needs GPU capacity; it does not stop Studio. Children use the parent's canvas, stage-one steps and model-only style. Segment metadata and the child source record the parent, the 22-frame overlap and 11-frame cut, plus the selected ancestor and its zero-based frame number if any. Segment records live under `FLUX3_SEGMENT_DIR` (default `~/.cache/flux3/segments`); the existing checkpoint and source stores remain separate. No parent tensors are copied or overwritten. The new MP4 is the **raw child**, including overlap; stitching is not part of this command.

For playback, the next segment's frame 11 replaces the last 11 frames of the previous segment. Longtake source packages also depend on the parent's checkpoint and the experiment's private node code: use the segment append command and recorded seed/parameters, not the standalone shot replay helper on an ordinary worker. This is a local backend, not a deployed HTTP service or Studio page.
