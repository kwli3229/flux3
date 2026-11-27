# 10Eros stage-two refinement

10Eros defaults to the original MMH3 refiner (`[comfy].refiner = "mmh3"`). Set `refiner = "synctile"` in `[comfy]` to opt into synchronized refinement. Run `scripts/setup-comfy.sh` when installing this version, before starting the worker. No additional weights are needed.

The default 10Eros layout is two full-height tiles with 128 px requested spatial overlap. SyncTile uses 73-frame refinement windows. On standalone shots the requested temporal window overlap is 22 frames. On extensions it follows the current Longtake `overlap_frames` (22 by default, or 39 or 56), even if the parent used a different overlap. Children inherit the parent's spatial layout and window length.

Both refiners use `[comfy].refiner_steps` for stage-two sampling, independently of the request's stage-one `steps`. The shipped 10Eros stack sets `refiner_steps = 1`; allowed values are integers from 1 to 12, with 6 used when the stack setting is omitted. Studio provides a **Refiner steps** control for generation and in the extension dialog. API clients can send `refiner_steps` in JSON or multipart generation and extension requests; omitting it uses the current stack default. The extension dialog starts with the selected generation value. Denoise remains 0.18. Restart Flux3 and refresh Studio after installing this change. One-step quality and timing have not yet been GPU-tested.

The graph saves the stage-one and refined AV checkpoints. The refined checkpoint combines the synchronized video latent with the stage-one audio latent. Streaming export preserves the video frame count and trims or pads audio to that duration.

The refiner and stream saver in `scripts/flux3_synctile` are adapted from alaintural/synctile-h3 at `74a0461b068cb593451d161fc1e2d5a23fab75a9` (MIT; license included). Flux3 supplies the existing H3 upscaler, configurable spatial overlap, checkpoint anchors and frame-preserving audio export.
