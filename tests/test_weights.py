from unittest.mock import patch

from flux3.constants import HF_DIT_ID, HF_KLEIN_ID, HF_PUP_ID, HF_TE_ID
from flux3.weights import download_weights


def test_downloads_atomicchat_files_and_local_vae():
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        return f"/cache/{filename.split('/')[-1]}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        paths = download_weights()
    assert paths.pup.endswith("FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf")
    assert paths.mmproj.endswith("mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf")
    assert paths.prompts.endswith("system_prompts.json")
    assert paths.te.endswith("Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf")
    assert paths.dit.endswith("FLUX-3-Image-Klein-AD-Q5_K.gguf")
    assert paths.vae == "/klein/ae.safetensors"
    assert (HF_PUP_ID, "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf") in calls
    assert (HF_TE_ID, "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf") in calls
    assert (HF_DIT_ID, "FLUX-3-Image-Klein-AD-Q5_K.gguf") in calls
    assert not any(repo == HF_KLEIN_ID for repo, _ in calls)


def test_vae_falls_back_to_atomicchat():
    def fake_hub(repo_id, filename, **kwargs):
        return f"/cache/{filename}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value=None),
    ):
        paths = download_weights()
    assert paths.vae == "/cache/vae/ae.safetensors"
