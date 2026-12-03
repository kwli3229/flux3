from pathlib import Path

import pytest

from flux3.errors import InvalidRequestError
from flux3.stack import _load_stack_file, list_stacks, load_stack, stack_form, stacks_dir


def test_stacks_dir_is_repo_stacks():
    path = stacks_dir()
    assert path.name == "stacks"
    assert (path / "flux-3-klein.toml").is_file()
    assert path == Path(__file__).resolve().parents[1] / "stacks"


def test_load_shipped_klein():
    stack = load_stack("flux-3-klein")
    assert stack.id == "flux-3-klein"
    assert stack.family == "klein"
    assert stack.weights.pup_repo == "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
    assert stack.weights.pup_file == "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf"
    assert stack.weights.mmproj_file == "mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf"
    assert stack.weights.prompts_file == "system_prompts.json"
    assert stack.weights.te_repo == "AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"
    assert stack.weights.te_file == "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf"
    assert stack.weights.dit_repo == "AtomicChat/FLUX-3-Image-Klein-GGUF"
    assert stack.weights.dit_file == "FLUX-3-Image-Klein-AD-Q5_K.gguf"
    assert stack.weights.vae_repo == "AtomicChat/FLUX-3-Image-Klein-GGUF"
    assert stack.weights.vae_file == "vae/ae.safetensors"
    assert stack.llama.ngl == 99
    assert stack.llama.ctx == 8192
    assert stack.sd.cfg_scale == 1.0
    assert stack.sd.sampling_method == "euler"
    assert stack.sd.force_sdxl_vae_conv_scale is False
    assert stack.sd.backend is None
    assert stack.sd.diffusion_fa is False
    assert stack.sd.default_strength is None
    assert stack.sd.scheduler is None
    assert stack.sd.sigmas is None
    assert stack.sd.vae_tiling is True
    assert stack.sd.vae_tile_size == "512x512"
    assert stack.sd.vae_tile_overlap == 0.5
    assert stack.limits.min_steps == 4
    assert stack.limits.max_steps == 16
    assert stack.limits.default_steps == 16
    assert stack.limits.default_size == "1024x1024"
    assert stack.limits.preset_size == ("1024x1024", "2048x1024", "1024x2048", "1920x1088", "1088x1920")
    assert stack.limits.max_edit_images == 10
    assert stack.pup.max_tokens == 3584
    assert stack.pup.presence_penalty == 1.5
    assert stack.pup.caption_format == "default"
    assert "User request: {instruction}" in stack.pup.i2i_scaffold


def test_load_shipped_sdxl():
    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    assert stack.id == "cyberrealistic-xl-v10-dmd2"
    assert stack.family == "sdxl"
    assert stack.weights.checkpoint_repo == "cyberdelia/CyberRealisticXL"
    assert stack.weights.checkpoint_file == "CyberRealisticXLPlay_V10.0_FP16.safetensors"
    assert stack.weights.pup_repo == "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
    assert stack.weights.te_repo is None
    assert stack.weights.dit_file is None
    assert stack.sd.sampling_method == "lcm"
    assert stack.sd.cfg_scale == 1.5
    assert stack.sd.clip_skip == 2
    assert stack.sd.negative_prompt == "sdxl_cyberrealistic_simpleneg"
    assert len(stack.embeddings) == 1
    assert stack.embeddings[0].repo == "LupusNyx/embedding"
    assert stack.embeddings[0].file == "sdxl_cyberrealistic_simpleneg-neg.safetensors"
    assert stack.embeddings[0].as_file == "sdxl_cyberrealistic_simpleneg.safetensors"
    assert stack.limits.min_steps == 8
    assert stack.limits.max_steps == 12
    assert stack.limits.default_steps == 8
    assert stack.limits.max_edit_images == 1
    assert len(stack.always_loras) == 1
    assert stack.always_loras[0].repo == "tianweiy/DMD2"
    assert stack.always_loras[0].file == "dmd2_sdxl_4step_lora_fp16.safetensors"
    assert stack.always_loras[0].strength == 0.7
    assert stack.sd.vae_tiling is True
    assert stack.sd.vae_tile_size == "256x256"
    assert stack.sd.vae_tile_overlap == 0.5
    assert stack.sd.force_sdxl_vae_conv_scale is True
    assert stack.sd.default_strength == 0.3
    assert stack.sd.backend is None
    assert stack.sd.diffusion_fa is False


def test_stack_form_klein_nulls_unsupported_fields():
    form = stack_form(load_stack("flux-3-klein"))
    assert form == {
        "min_steps": 4,
        "max_steps": 16,
        "default_steps": 16,
        "default_size": "1024x1024",
        "preset_size": ["1024x1024", "2048x1024", "1024x2048", "1920x1088", "1088x1920"],
        "max_edit_images": 10,
        "negative_prompt": None,
        "strength": None,
        "family": "klein",
        "min_frames": None,
        "max_frames": None,
        "default_frames": None,
        "tile_cols": None,
        "tile_rows": None,
        "tile_overlap": None,
        "tile_fade": None,
        "masked_area_noise": None,
        "ref_image_size": None,
        "refiner_steps": None,
        "caption_format": "default",
    }


def test_stack_form_sdxl_uses_stack_limits_and_negative():
    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    form = stack_form(stack)
    assert form == {
        "min_steps": 8,
        "max_steps": 12,
        "default_steps": 8,
        "default_size": "1024x1024",
        "preset_size": ["1024x1024", "2048x2048", "1920x1088", "2048x1024"],
        "max_edit_images": 1,
        "negative_prompt": stack.sd.negative_prompt,
        "strength": 0.3,
        "family": "sdxl",
        "min_frames": None,
        "max_frames": None,
        "default_frames": None,
        "tile_cols": None,
        "tile_rows": None,
        "tile_overlap": None,
        "tile_fade": None,
        "masked_area_noise": None,
        "ref_image_size": None,
        "refiner_steps": None,
        "caption_format": "default",
    }
    assert form["negative_prompt"] == "sdxl_cyberrealistic_simpleneg"


def test_list_stacks_includes_klein():
    ids = [s.id for s in list_stacks()]
    assert "flux-3-klein" in ids


def test_load_shipped_h3():
    stack = load_stack("minimax-h3-image-heretic-q4")
    assert stack.id == "minimax-h3-image-heretic-q4"
    assert stack.family == "h3"
    assert stack.weights.dit_repo == "AtomicChat/MiniMax-H3-Image-GGUF"
    assert stack.weights.dit_file == "MiniMax-H3-Image-AD-Q4_K.gguf"
    assert stack.weights.te_repo == "nif0/Qwen3-VL-32B-Instruct-ultra-uncensored-heretic-H3-GGUF"
    assert stack.weights.te_file == "Qwen3-VL-32B-Ultra-Heretic-H3-L0-49-Q4_K_M.gguf"
    assert stack.weights.te_vision_file == "Qwen3-VL-32B-Ultra-Heretic-H3-mmproj-f16.gguf"
    assert stack.weights.vae_repo == "Comfy-Org/MiniMax-H3-Image"
    assert stack.weights.vae_file == "vae/minimax_h3_image_vae_fp16.safetensors"
    assert stack.sd.offload_to_cpu is True
    assert stack.sd.max_vram == 12
    assert stack.sd.diffusion_fa is True
    assert stack.llama.ngl == 99
    assert stack.llama.mmproj_offload is True
    assert stack.sd.sigmas == "minimax-h3-image"
    assert stack.sd.vae_tiling is False
    assert stack.sd.vae_tile_size is None
    assert stack.sd.vae_tile_overlap is None
    assert stack.limits.min_steps == 6
    assert stack.limits.max_steps == 6
    assert stack.limits.default_steps == 6
    assert stack.limits.max_edit_images == 10
    form = stack_form(stack)
    assert form["negative_prompt"] is None
    assert form["strength"] is None
    assert form["default_steps"] == 6
    assert stack.always_loras == ()


def test_load_shipped_qwen_image_21_turbo_uncensored():
    stack = load_stack("qwen-image-21-turbo-uncensored")
    assert stack.id == "qwen-image-21-turbo-uncensored"
    assert stack.family == "qwen"
    assert stack.weights.dit_repo == "AtomicChat/Qwen-Image-2.1-Turbo-GGUF"
    assert stack.weights.dit_file == "Qwen-Image-2.1-Turbo-Q8_0.gguf"
    assert stack.weights.te_repo == "AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF"
    assert stack.weights.te_file == "Qwen-Image-2.1-Turbo-Uncensored-Q8_0.gguf"
    assert stack.weights.te_vision_file == "mmproj-Qwen-Image-2.1-Turbo-Uncensored-F16.gguf"
    assert stack.weights.vae_file == "vae/qwen_image_2.1_vae_bf16.safetensors"
    assert stack.sd.cfg_scale == 1.0
    assert stack.sd.sampling_method == "euler"
    assert stack.sd.sigmas == "qwen-image-2.1-turbo"
    assert stack.sd.offload_to_cpu is True
    assert stack.sd.max_vram == 16
    assert stack.sd.model_args == "qwen_image_2_1_prefix_cache=true"
    assert stack.sd.vae_tiling is True
    assert stack.sd.vae_tile_size == "256x256"
    assert stack.sd.vae_tile_overlap == 0.5
    assert stack.limits.default_steps == 8
    assert stack.limits.min_steps == 8
    assert stack.limits.max_steps == 8
    form = stack_form(stack)
    assert form["family"] == "qwen"
    assert form["negative_prompt"] is None
    assert form["strength"] is None
    assert form["default_steps"] == 8
    assert form["max_steps"] == 8


def test_load_shipped_h3v_hyperflow():
    stack = load_stack("hyperflow-h3-flash-fl2va")
    assert stack.id == "hyperflow-h3-flash-fl2va"
    assert stack.family == "h3v-sdcpp"
    assert stack.weights.dit_file.endswith("minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
    assert stack.weights.audio_vae_file == "vae/minimax_h3_audio_vae_fp32.safetensors"
    assert stack.sd.sigmas == "hyperflow-h3-flash-4"
    assert stack.sd.hires_upscaler == "h3-latent-upscaler-3d"
    assert stack.weights.hires_upscaler_repo == "LBH-123-AI/Minimax_h3_latent_Upscaler"
    assert stack.weights.hires_upscaler_dest_name() == "h3-latent-upscaler-3d.safetensors"
    assert stack.sd.hires_width == 1312
    assert stack.sd.hires_height == 736
    assert stack.limits.default_frames == 192
    assert stack.limits.min_frames == 5
    assert stack.limits.max_frames == 362
    assert stack.limits.max_edit_images == 0
    assert stack.limits.default_steps == 4
    assert stack.sd.vae_tiling is True
    assert stack.sd.vae_tile_size == "256x256"
    assert stack.sd.vae_tile_overlap == 0.5
    assert stack.sd.backend == "all=cuda"
    assert stack.sd.diffusion_fa is True
    form = stack_form(stack)
    assert form["negative_prompt"] is None
    assert form["strength"] is None
    assert form["default_size"] == "640x352"
    assert form["preset_size"] == ["640x352", "864x480", "1280x736"]
    assert form["family"] == "h3v-sdcpp"
    assert form["default_frames"] == 192


def test_load_shipped_10eros_comfy():
    stack = load_stack("10eros-max-turbo-beta7")
    assert stack.id == "10eros-max-turbo-beta7"
    assert stack.family == "h3v-comfy"
    assert stack.comfy_workflow == "stacks/10eros-max-turbo-beta7.json"
    assert stack.workflow_path() is not None and stack.workflow_path().is_file()
    assert stack.weights.dit_repo == "LokkenJP/TenEros_Max_optimized_learned"
    assert stack.weights.dit_file == "Older_ErosMax/beta7fix1/10Eros_Max_h3_8stepTURBO_beta7_fix1_activation_learned_HQ.safetensors"
    assert stack.weights.te_repo == "Comfy-Org/MiniMax-H3"
    assert stack.weights.te_file == "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    assert stack.weights.semantic_bridge_file == "MiniMaxH3_SemanticBridge_v1.safetensors"
    assert stack.weights.hires_upscaler_dest_name() == "h3-latent-upscaler-3d.safetensors"
    assert stack.limits.default_steps == 8
    assert stack.limits.default_frames == 56
    assert stack.limits.default_size == "1920x1088"
    assert stack.limits.preset_size == ("1920x1088", "1088x1920", "1280x736", "1024x576")
    assert stack_form(stack)["video_loras"] == [
        {"id": "seedreamstyle", "label": "Seedreamstyle",
         "file": "Seedreamstyle_H3_Resume_6K.safetensors", "strength": 0.75},
        {"id": "hmnsfw-extreme-realism", "label": "HMNSFW Extreme Realism",
         "file": "HMNSFW-Extreme-Realism.safetensors", "strength": 0.75},
    ]
    form = stack_form(stack)
    assert form["negative_prompt"] is None
    assert form["strength"] is None
    assert form["caption_format"] is None
    assert form["family"] == "h3v-comfy"
    assert form["default_frames"] == 56
    assert form["min_frames"] == 5
    assert form["max_frames"] == 362
    assert form["max_edit_images"] == 2
    assert stack.limits.max_edit_images == 2
    assert stack.comfy.tile_cols == 2
    assert stack.comfy.tile_rows == 1
    assert stack.comfy.tile_overlap == 128
    assert stack.comfy.tile_fade == 64
    assert stack.comfy.refiner_steps == 1
    assert stack.comfy.masked_area_noise == 0.08
    assert form["tile_cols"] == 2
    assert form["tile_rows"] == 1
    assert form["tile_overlap"] == 128
    assert form["tile_fade"] == 64
    assert form["refiner_steps"] == 1
    assert form["masked_area_noise"] == 0.08
    assert stack.comfy.ref_image_size == "max"
    assert form["ref_image_size"] == "max"


def test_comfy_missing_workflow_is_parse_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "10eros-max-turbo-beta7.toml"
    text = src.read_text().replace(
        'workflow = "stacks/10eros-max-turbo-beta7.json"',
        'workflow = "stacks/does-not-exist-10eros.json"',
        1,
    )
    (tmp_path / "10eros-max-turbo-beta7.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as trans:
        load_stack("10eros-max-turbo-beta7")
    assert trans.value.param == "comfy.workflow"


def test_h3_with_audio_vae_is_mix_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "minimax-h3-image-heretic-q4.toml"
    text = src.read_text()
    text = text.replace(
        'vae_file = "vae/minimax_h3_image_vae_fp16.safetensors"',
        'vae_file = "vae/minimax_h3_image_vae_fp16.safetensors"\naudio_vae_repo = "Comfy-Org/MiniMax-H3"\naudio_vae_file = "vae/minimax_h3_audio_vae_fp32.safetensors"',
        1,
    )
    (tmp_path / "minimax-h3-image-heretic-q4.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("minimax-h3-image-heretic-q4")
    assert "audio_vae" in exc.value.message


def test_h3v_without_audio_vae_is_parse_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "hyperflow-h3-flash-fl2va.toml"
    text = src.read_text()
    for line in (
        "audio_vae_repo = ",
        "audio_vae_file = ",
        "hires_upscaler = ",
        "hires_width = ",
        "hires_height = ",
        "min_frames = ",
        "max_frames = ",
        "default_frames = ",
    ):
        text = "\n".join(row for row in text.splitlines() if not row.startswith(line)) + "\n"
    (tmp_path / "hyperflow-h3-flash-fl2va.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("hyperflow-h3-flash-fl2va")
    assert exc.value.param in {"weights.audio_vae_repo", "weights.audio_vae_file"}


def test_load_shipped_janku_v5_illustrious():
    stack = load_stack("janku-v5-illustrious")
    assert stack.id == "janku-v5-illustrious"
    assert stack.family == "sdxl"
    assert stack.weights.checkpoint_repo == "Bairyk/JANKUV5NSFWTrainedNoobai_v50.safetensors"
    assert stack.weights.checkpoint_file == "JANKUV5NSFWTrainedNoobai_v50.safetensors"
    assert stack.sd.sampling_method == "euler_a"
    assert stack.sd.cfg_scale == 3.0
    assert stack.sd.clip_skip == 2
    assert stack.limits.min_steps == 20
    assert stack.limits.max_steps == 40
    assert stack.limits.default_steps == 30
    assert stack.limits.max_edit_images == 1
    assert stack.always_loras == ()
    assert stack.sd.negative_prompt == "lazyneg"
    assert stack.sd.prompt_prefix == "lazypos"
    assert stack.sd.vae_tiling is True
    assert stack.sd.vae_tile_size == "256x256"
    assert stack.sd.vae_tile_overlap == 0.5
    assert stack.sd.force_sdxl_vae_conv_scale is True
    assert stack.sd.default_strength == 0.3
    assert [e.file for e in stack.embeddings] == ["lazyneg.safetensors", "lazypos.safetensors"]
    assert stack.embeddings[0].repo == "Novachrono93/Lazyneg"
    assert stack.embeddings[1].repo == "Novachrono93/Lazypos"
    form = stack_form(stack)
    assert form["default_steps"] == 30
    assert form["strength"] == 0.3
    assert form["negative_prompt"] == "lazyneg"


def test_list_stacks_includes_sdxl():
    ids = [s.id for s in list_stacks()]
    assert "flux-3-klein" in ids
    assert "cyberrealistic-xl-v10-dmd2" in ids
    assert "janku-v5-illustrious" in ids
    assert "minimax-h3-image-heretic-q4" in ids
    assert "hyperflow-h3-flash-fl2va" in ids
    assert "10eros-max-turbo-beta7" in ids
    assert "qwen-image-21-turbo-uncensored" in ids


def test_unknown_family_is_parse_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    (tmp_path / "flux-3-klein.toml").write_text(
        src.read_text().replace('family = "klein"', 'family = "flux"', 1)
    )
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "family" in exc.value.message


def test_klein_vae_tile_size_without_tiling_is_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    text = src.read_text().replace("vae_tiling = true", "vae_tiling = false", 1)
    (tmp_path / "flux-3-klein.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "vae_tiling" in exc.value.message


def test_klein_vae_tile_overlap_out_of_range(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    text = src.read_text().replace("vae_tile_overlap = 0.5", "vae_tile_overlap = 0.9", 1)
    (tmp_path / "flux-3-klein.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "vae_tile_overlap" in exc.value.message


def test_preset_size_must_be_width_x_height(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    text = src.read_text().replace(
        'preset_size = ["2048x1024", "1024x2048", "1920x1088", "1088x1920"]',
        'preset_size = ["half"]',
        1,
    )
    (tmp_path / "flux-3-klein.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert exc.value.param == "limits.preset_size"


def test_unknown_pup_caption_format_is_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    text = src.read_text().replace('caption_format = "default"', 'caption_format = "nope"', 1)
    (tmp_path / "flux-3-klein.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "unknown caption format" in exc.value.message
    assert exc.value.param == "pup.caption_format"


def test_sdxl_default_strength_out_of_range(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "cyberrealistic-xl-v10-dmd2.toml"
    text = src.read_text().replace("default_strength = 0.3", "default_strength = 1.5", 1)
    (tmp_path / "cyberrealistic-xl-v10-dmd2.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("cyberrealistic-xl-v10-dmd2")
    assert "default_strength" in exc.value.message


def test_klein_vae_tile_size_must_be_pixels(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    text = src.read_text().replace('vae_tile_size = "512x512"', 'vae_tile_size = "half"', 1)
    (tmp_path / "flux-3-klein.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "vae_tile_size" in exc.value.message


def test_klein_with_checkpoint_is_mix_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    text = src.read_text().replace(
        'vae_file = "vae/ae.safetensors"',
        'vae_file = "vae/ae.safetensors"\ncheckpoint_repo = "x"\ncheckpoint_file = "y.safetensors"',
        1,
    )
    (tmp_path / "flux-3-klein.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "checkpoint" in exc.value.message


def test_sdxl_with_dit_is_mix_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "cyberrealistic-xl-v10-dmd2.toml"
    text = src.read_text().replace(
        'prompts_file = "system_prompts.json"',
        'prompts_file = "system_prompts.json"\ndit_repo = "x"\ndit_file = "y.gguf"',
        1,
    )
    (tmp_path / "cyberrealistic-xl-v10-dmd2.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("cyberrealistic-xl-v10-dmd2")
    assert "dit" in exc.value.message


def test_klein_with_always_loras_is_mix_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    text = src.read_text().replace(
        'family = "klein"',
        'family = "klein"\nalways_loras = []',
        1,
    )
    (tmp_path / "flux-3-klein.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "always_loras" in exc.value.message
    assert exc.value.param == "always_loras"


def test_sdxl_always_lora_strength_out_of_range(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "cyberrealistic-xl-v10-dmd2.toml"
    (tmp_path / "cyberrealistic-xl-v10-dmd2.toml").write_text(
        src.read_text().replace("strength = 0.7", "strength = 3", 1)
    )
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("cyberrealistic-xl-v10-dmd2")
    assert "strength" in exc.value.message
    assert "0" in exc.value.message and "2" in exc.value.message


def test_klein_with_embeddings_is_mix_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    text = src.read_text().replace(
        'family = "klein"',
        'family = "klein"\nembeddings = []',
        1,
    )
    (tmp_path / "flux-3-klein.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "embeddings" in exc.value.message
    assert exc.value.param == "embeddings"


def test_sdxl_embeddings_must_be_list(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "janku-v5-illustrious.toml"
    text = src.read_text()
    text = text[: text.index("[[embeddings]]")]
    text = text.replace('family = "sdxl"', 'family = "sdxl"\nembeddings = "nope"', 1)
    (tmp_path / "janku-v5-illustrious.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("janku-v5-illustrious")
    assert "embeddings" in exc.value.message


def test_sdxl_always_loras_must_be_list(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "cyberrealistic-xl-v10-dmd2.toml"
    text = src.read_text()
    text = text[: text.index("[[always_loras]]")]
    text = text.replace('family = "sdxl"', 'family = "sdxl"\nalways_loras = "nope"', 1)
    (tmp_path / "cyberrealistic-xl-v10-dmd2.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("cyberrealistic-xl-v10-dmd2")
    assert "always_loras" in exc.value.message


def test_unknown_id_is_invalid_request():
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("definitely-missing")
    assert exc.value.param == "id"
    assert "stack not found" in exc.value.message
    assert exc.value.status_code == 400


def test_list_and_load_from_tmp_dir(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    (tmp_path / "flux-3-klein.toml").write_text(src.read_text())
    extra = src.read_text().replace('id = "flux-3-klein"', 'id = "extra"', 1)
    (tmp_path / "extra.toml").write_text(extra)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    ids = sorted(s.id for s in list_stacks())
    assert ids == ["extra", "flux-3-klein"]
    assert load_stack("extra").id == "extra"


def _install_klein_and_extra(tmp_path, monkeypatch, extra_text: str) -> None:
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    (tmp_path / "flux-3-klein.toml").write_text(src.read_text())
    (tmp_path / "extra.toml").write_text(extra_text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)


def test_invalid_toml_sibling_does_not_poison_klein(tmp_path, monkeypatch):
    _install_klein_and_extra(tmp_path, monkeypatch, "this is { not valid toml")
    ids = [s.id for s in list_stacks()]
    assert ids == ["flux-3-klein"]
    assert load_stack("flux-3-klein").id == "flux-3-klein"


def test_missing_weights_sibling_does_not_poison_klein(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    extra = src.read_text().replace('id = "flux-3-klein"', 'id = "extra"', 1)
    extra = extra[: extra.index("[weights]")] + extra[extra.index("[llama]"):]
    _install_klein_and_extra(tmp_path, monkeypatch, extra)
    ids = [s.id for s in list_stacks()]
    assert ids == ["flux-3-klein"]
    assert load_stack("flux-3-klein").id == "flux-3-klein"


def test_wrong_type_ngl_sibling_skipped(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    extra = src.read_text().replace('id = "flux-3-klein"', 'id = "extra"', 1)
    extra = extra.replace("ngl = 99", 'ngl = "99"', 1)
    _install_klein_and_extra(tmp_path, monkeypatch, extra)
    ids = [s.id for s in list_stacks()]
    assert ids == ["flux-3-klein"]
    assert load_stack("flux-3-klein").id == "flux-3-klein"


def test_wrong_type_ngl_message_is_not_required(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    extra = src.read_text().replace("ngl = 99", 'ngl = "99"', 1)
    path = tmp_path / "broken.toml"
    path.write_text(extra)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        _load_stack_file(path)
    assert "required" not in exc.value.message
    assert "integer" in exc.value.message
    assert "ngl" in exc.value.message
    assert "broken.toml" in exc.value.message


def test_blank_id_sibling_does_not_poison_klein(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    extra = src.read_text().replace('id = "flux-3-klein"', 'id = ""', 1)
    _install_klein_and_extra(tmp_path, monkeypatch, extra)
    ids = [s.id for s in list_stacks()]
    assert ids == ["flux-3-klein"]
    assert load_stack("flux-3-klein").id == "flux-3-klein"


def test_load_stack_broken_target_reports_parse_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    (tmp_path / "flux-3-klein.toml").write_text(src.read_text().replace("ngl = 99", 'ngl = "99"', 1))
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "integer" in exc.value.message
    assert "ngl" in exc.value.message
    assert "stack not found" not in exc.value.message


def test_load_stack_unknown_with_broken_sibling_is_not_found(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    extra = src.read_text().replace('id = "flux-3-klein"', 'id = "extra"', 1)
    extra = extra.replace("ngl = 99", 'ngl = "99"', 1)
    _install_klein_and_extra(tmp_path, monkeypatch, extra)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("nope")
    assert exc.value.message == "stack not found"
    assert "integer" not in exc.value.message
    assert "ngl" not in exc.value.message


def test_load_stack_broken_target_invalid_toml(tmp_path, monkeypatch):
    (tmp_path / "flux-3-klein.toml").write_text("this is { not valid toml")
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "stack not found" not in exc.value.message
    assert "invalid stack file" in exc.value.message or "flux-3-klein.toml" in exc.value.message
