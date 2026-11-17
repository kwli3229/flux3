from dataclasses import replace
from unittest.mock import patch

from flux3.constants import HF_KLEIN_ID
from flux3.stack import load_stack
from flux3.weights import download_weights


def test_downloads_stack_files_and_local_vae():
    stack = load_stack("flux-3-klein")
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        return f"/cache/{filename.split('/')[-1]}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        paths = download_weights(stack)
    assert paths.pup.endswith(stack.weights.pup_file)
    assert paths.mmproj.endswith(stack.weights.mmproj_file)
    assert paths.prompts.endswith(stack.weights.prompts_file)
    assert paths.te.endswith(stack.weights.te_file)
    assert paths.dit.endswith(stack.weights.dit_file)
    assert paths.vae == "/klein/ae.safetensors"
    assert (stack.weights.pup_repo, stack.weights.pup_file) in calls
    assert (stack.weights.te_repo, stack.weights.te_file) in calls
    assert (stack.weights.dit_repo, stack.weights.dit_file) in calls
    assert not any(repo == HF_KLEIN_ID for repo, _ in calls)


def test_vae_falls_back_to_stack_vae():
    stack = load_stack("flux-3-klein")

    def fake_hub(repo_id, filename, **kwargs):
        return f"/cache/{filename}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value=None),
    ):
        paths = download_weights(stack)
    assert paths.vae == f"/cache/{stack.weights.vae_file}"


def test_download_uses_stack_fields_not_klein_names():
    klein = load_stack("flux-3-klein")
    stack = replace(
        klein,
        weights=replace(klein.weights, pup_repo="org/other", pup_file="other.gguf"),
    )
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        return f"/cache/{filename}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        paths = download_weights(stack)
    assert ("org/other", "other.gguf") in calls
    assert paths.pup.endswith("other.gguf")


def test_sdxl_downloads_checkpoint_and_skips_klein_vae(tmp_path, monkeypatch):
    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    cache = tmp_path / "cache"
    loras = tmp_path / "loras"
    monkeypatch.setenv("FLUX3_LORA_DIR", str(loras))
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        path = cache / filename.replace("/", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return str(path)

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        paths = download_weights(stack)
    assert paths.checkpoint.endswith("CyberRealisticXLPlay_V10.0_FP16.safetensors") or "CyberRealisticXLPlay_V10.0_FP16.safetensors" in paths.checkpoint
    assert paths.te == ""
    assert paths.dit == ""
    assert paths.vae == ""
    assert not any(repo == HF_KLEIN_ID for repo, _ in calls)
    assert (stack.weights.checkpoint_repo, stack.weights.checkpoint_file) in calls
    dest = loras / "dmd2_sdxl_4step_lora_fp16.safetensors"
    assert dest.is_file()
    assert dest.read_bytes() == b"x"
    assert (stack.always_loras[0].repo, stack.always_loras[0].file) in calls
    assert (stack.embeddings[0].repo, stack.embeddings[0].file) in calls


def test_sdxl_downloads_embeddings_into_embd_dir(tmp_path, monkeypatch):
    stack = load_stack("janku-v5-illustrious")
    cache = tmp_path / "cache"
    embeds = tmp_path / "embeddings"
    monkeypatch.setenv("FLUX3_EMBD_DIR", str(embeds))
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        path = cache / filename.replace("/", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"emb")
        return str(path)

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        download_weights(stack)
    dest = embeds / "lazyneg.safetensors"
    assert dest.is_file()
    assert dest.read_bytes() == b"emb"
    assert (embeds / "lazypos.safetensors").is_file()
    assert (stack.embeddings[0].repo, stack.embeddings[0].file) in calls
    assert (stack.embeddings[1].repo, stack.embeddings[1].file) in calls


def test_sdxl_embedding_as_file_renames_on_copy(tmp_path, monkeypatch):
    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    cache = tmp_path / "cache"
    embeds = tmp_path / "embeddings"
    monkeypatch.setenv("FLUX3_EMBD_DIR", str(embeds))
    monkeypatch.setenv("FLUX3_LORA_DIR", str(tmp_path / "loras"))

    def fake_hub(repo_id, filename, **kwargs):
        path = cache / filename.replace("/", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"emb")
        return str(path)

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        download_weights(stack)
    dest = embeds / "sdxl_cyberrealistic_simpleneg.safetensors"
    assert dest.is_file()
    assert dest.read_bytes() == b"emb"
    assert not (embeds / "sdxl_cyberrealistic_simpleneg-neg.safetensors").exists()


def test_h3v_downloads_audio_vae(tmp_path, monkeypatch):
    stack = load_stack("hyperflow-h3-flash-fl2va")
    cache = tmp_path / "cache"
    hires = tmp_path / "hires"
    monkeypatch.setenv("FLUX3_HIRES_DIR", str(hires))
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        path = cache / filename.replace("/", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return str(path)

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        paths = download_weights(stack)
    assert "minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf" in paths.dit
    assert "minimax_h3_video_vae_fp16.safetensors" in paths.vae
    assert "minimax_h3_audio_vae_fp32.safetensors" in paths.audio_vae
    assert (stack.weights.audio_vae_repo, stack.weights.audio_vae_file) in calls
    assert (stack.weights.hires_upscaler_repo, stack.weights.hires_upscaler_file) in calls
    dest = hires / "h3-latent-upscaler-3d.safetensors"
    assert dest.is_file()
    assert dest.read_bytes() == b"x"
    assert not any(repo == HF_KLEIN_ID for repo, _ in calls)


def test_comfy_downloads_and_symlinks(tmp_path, monkeypatch):
    stack = load_stack("10eros-max-turbo-beta7")
    cache = tmp_path / "cache"
    models = tmp_path / "models"
    monkeypatch.setenv("FLUX3_MODELS_DIR", str(models))
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        path = cache / filename.replace("/", "_")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"w")
        return str(path)

    with patch("flux3.weights.hf_hub_download", side_effect=fake_hub):
        paths = download_weights(stack)
    from pathlib import Path

    assert "10Eros_Max_h3_8stepTURBO_beta7_fix1_activation_learned_HQ.safetensors" in paths.dit
    assert (models / "diffusion_models" / Path(paths.dit).name).is_symlink()
    assert (models / "vae" / Path(paths.vae).name).is_symlink()
    assert (stack.weights.dit_repo, stack.weights.dit_file) in calls
    assert (stack.weights.semantic_bridge_repo, stack.weights.semantic_bridge_file) in calls
    assert (models / "semantic_bridge" / "MiniMaxH3_SemanticBridge_v1.safetensors").is_symlink()
