# 10Eros stage-two refinement

`[comfy].refiner = "synctile"` selects synchronized refinement. Use `"mmh3"` for the original refiner. Run `scripts/setup-comfy.sh` when installing this version, before starting the worker. No additional weights are needed.

The default 10Eros layout is two full-height tiles with 128 px requested overlap. The graph keeps the original six-step scheduler at 0.18 denoise, uses 73-frame refinement windows with 39 frames of temporal overlap, and saves the stage-one and refined AV checkpoints. The refined checkpoint combines the synchronized video latent with the stage-one audio latent. Streaming export preserves the video frame count and trims or pads audio to that duration. SyncTile children inherit the parent's resolved tile/window settings; the separate Longtake anchor length remains 22 or 39 frames.

The refiner and stream saver in `scripts/flux3_synctile` are adapted from alaintural/synctile-h3 at `74a0461b068cb593451d161fc1e2d5a23fab75a9` (MIT; license included). Flux3 supplies the existing H3 upscaler, configurable spatial overlap, checkpoint anchors and frame-preserving audio export.
