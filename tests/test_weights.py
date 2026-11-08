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
