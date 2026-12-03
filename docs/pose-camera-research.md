# Pose and camera research

Research only: no weights installed, GPU runs, or service changes. Sources inspected through web search, model cards, and Hugging Face CLI metadata. Model-card quality claims are not local benchmark results.

## Findings

### Camera: FLUX 3 Klein angles LoRA

https://huggingface.co/akhaliq/flux-3-image-klein-angles-lora

Revision checked: `41425f3e32cc0509293e9aa8d04c0c89f9a90190`.

Targets **FLUX 3 Image Klein base**, not FLUX.2. Card documents eight azimuths, five elevations, optional close-up, and `<mva>` prompt grammar. Example: `<mva> right side view, elevated shot`. Card explicitly removes the prompt upsampler and demonstrates 50 steps with the undistilled base. Training: rank 16, 512px, synthetic render pairs. License: FLUX Kommunity License. Card warns real-photo generalization is uneven and plain objects can be replaced by hallucinated subjects/scenes.

This is the closest camera candidate to our current model family. It is not yet verified against our quantized sd.cpp stack or LoRA loader. Our current preset allows 4–16 steps; a faithful 50-step test would need a separate preset/runtime. Preserve raw control prompts. No 4090 latency claim established.

### Pose: RefControl FLUX.2 Klein 9B

https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-pose-lora

Revision checked: `e562c72fff89579fab70b05b03669dd51dbd2ff1`.

Trained to combine image 1 (DWPose skeleton on black) with image 2 (identity/reference). Trigger: `apply pose from image 1 with reference from image 2`. Recommended weight 0.8–1.0. Card recommends FLUX.2 Klein base 9B at about 50 steps/guidance 4; says distilled 9B at four steps/guidance 1 works with potentially lower identity/pose fidelity. Adapter metadata: Apache-2.0; base model terms still apply.

Important: FLUX.2 adapter, **not a drop-in for our FLUX 3 model**. This is learned reference conditioning via LoRA, not a conventional ControlNet branch. Requires a separate model stack and evaluation of quantization/VRAM.

### Qwen alternative

https://huggingface.co/InstantX/Qwen-Image-ControlNet-Union

Official card supports canny, soft edge, depth, and pose; uses DWPose for pose and Depth Anything for depth. Example uses Qwen-Image, 30 steps, control strength 0.8–1.0, with native ComfyUI support. Community tutorials pair it with Qwen-Image-Edit-2509, but the official card alone does not establish that edit variant or every combined identity/pose/depth configuration.

https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA

Camera LoRA trained for Qwen-Image-Edit-2511. Card describes 96 camera combinations: 8 azimuths, 4 elevations, 3 distances; `<sks>` prompt grammar. A public Space combines it with 2511 Lightning four-step weights:
https://huggingface.co/spaces/multimodalart/qwen-image-multiple-angles-3d-camera/blob/main/app.py

Do not infer that the Qwen-Image ControlNet, 2509 edit workflows, 2511 angles adapter, and Lightning all compose correctly without testing. Quantized execution and offloading on a 24GB 4090 need measurement.

### Editor

https://github.com/x6ud/pose-search (MIT code)
https://angleref.com/bodies

pose-search supplies an editable mannequin and photo matching; Angle Ref provides useful pose/view interaction examples. Photo search is not generation. Dataset/photo rights are separate from MIT source licensing. MediaPipe landmarks must be mapped/rendered to the target pose representation; arbitrary joint colors are insufficient. Retain editable rig and camera state separately from raster reference maps.

## Recommended evaluation

1. Camera: test FLUX 3 angles on its documented base workflow first, bypassing prompt upsampling. Compare front/side/back/elevated views, original identity and clothing, and background retention. Treat angle descriptors as learned view guidance, not calibrated camera matrices or exact focal length control.
2. Pose: test FLUX.2 RefControl base versus distilled four-step separately. Use the same reference subject and DWPose input; compare joint placement, face/clothing retention, crossed limbs, sitting, side/back views.
3. Record cold loading separately from warm inference, peak VRAM/RAM, seed/settings, and output resolution. Use normalized detected-joint error plus visual review; detectors can fail on occlusion and stylized bodies.
4. Test combined pose/camera only after each passes separately. Two-stage editing can compound identity drift. Neither a skeleton nor a camera LoRA reconstructs unseen scene geometry.
5. Build Studio controls around the winning backend: Pose, Camera, reference role ordering, saved rig/camera state, queued preview and final render. Avoid claiming exact camera geometry from discrete learned angle prompts.

GPU benchmarking requires an exclusive service window and `/tmp/flux3-source-gpu.lock`. No downloads or runtime changes are part of this research.
