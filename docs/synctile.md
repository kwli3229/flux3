# 10Eros stage-two refinement

10Eros defaults to the original MMH3 refiner (`[comfy].refiner = "mmh3"`). Set `refiner = "synctile"` in `[comfy]` to opt into synchronized refinement. Run `scripts/setup-comfy.sh` when installing this version, before starting the worker. No additional weights are needed.

The default 10Eros layout is two full-height tiles with 128 px requested spatial overlap. SyncTile uses 73-frame refinement windows. On standalone shots the requested temporal window overlap is 22 frames. On extensions it follows the current Longtake `overlap_frames` (22 by default, or 39 or 56), even if the parent used a different overlap. Children inherit the parent's spatial layout and window length.

The graph keeps the original six-step scheduler at 0.18 denoise and saves the stage-one and refined AV checkpoints. The refined checkpoint combines the synchronized video latent with the stage-one audio latent. Streaming export preserves the video frame count and trims or pads audio to that duration.

The refiner and stream saver in `scripts/flux3_synctile` are adapted from alaintural/synctile-h3 at `74a0461b068cb593451d161fc1e2d5a23fab75a9` (MIT; license included). Flux3 supplies the existing H3 upscaler, configurable spatial overlap, checkpoint anchors and frame-preserving audio export.
