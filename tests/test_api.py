import base64
import json
import time
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from flux3.api import create_app
from flux3.constants import MODEL_ID
from flux3.errors import ServerError
from flux3.filenames import filename_stem
from tests.fake_engine import (
    BlockingEngine,
    BoomEngine,
    FakeEngine,
    LoadingEngine,
    tiny_jpeg_bytes,
    tiny_png_bytes,
)


def test_health_ok_when_ready():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": MODEL_ID}


def test_health_model_is_loaded_stack_id():
    engine = FakeEngine()
    engine.stack_id = "other"
    response = TestClient(create_app(engine)).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "other"}


def test_health_503_when_loading():
    client = TestClient(create_app(LoadingEngine()))
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "loading"}


def test_models_lists_every_stack_with_loaded_flag():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    ids = [row["id"] for row in body["data"]]
    assert "flux-3-klein" in ids
    for row in body["data"]:
        assert row["object"] == "model"
        assert type(row["created"]) is int
        assert row["created"] == 0
        assert row["owned_by"] == "flux3"
        assert row["loaded"] is (row["id"] == engine.stack_id)
        form = row["form"]
        if row["family"] in {"text-maya", "text-llama", "text-basalt"}:
            context, extra_modalities = {
                "inkling-2-mini-ud-q4-xl-maya": (262144, []),
                "inkling-2-mini-abliterated-ud-q4-xl-maya": (262144, []),
                "qwen4-35b-a3b-uncensored-nvfp4-basalt": (786432, ["video", "audio"]),
                "inkling-2-mini-uncensored-nvfp4-basalt": (262144, ["audio"]),
            }[row["id"]]
            assert row["input_modalities"] == ["text", "image", *extra_modalities]
            assert row["output_modalities"] == ["text"]
            assert form == {"family": row["family"], "context_length": context}
            continue
        assert row["family"] in {"klein", "sdxl", "h3", "h3v-sdcpp", "h3v-comfy", "qwen"}
        extra_fields = {"video_loras"} if row["id"] == "10eros-max-turbo-beta7" else set()
        assert set(form) - extra_fields == {
            "min_steps",
            "max_steps",
            "default_steps",
            "default_size",
            "preset_size",
            "max_edit_images",
            "negative_prompt",
            "strength",
            "family",
            "min_frames",
            "max_frames",
            "default_frames",
            "tile_cols",
            "tile_rows",
            "tile_overlap",
            "tile_fade",
            "masked_area_noise",
            "ref_image_size",
            "refiner_steps",
            "caption_format",
        }
    klein = next(row for row in body["data"] if row["id"] == "flux-3-klein")
    assert klein["family"] == "klein"


def test_models_form_follows_each_stack():
    body = TestClient(create_app(FakeEngine())).get("/v1/models").json()
    klein = next(row for row in body["data"] if row["id"] == "flux-3-klein")
    xl = next(row for row in body["data"] if row["id"] == "cyberrealistic-xl-v10-dmd2")
    assert klein["form"] == {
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
    assert xl["form"]["min_steps"] == 8
    assert xl["form"]["max_steps"] == 12
    assert xl["form"]["default_steps"] == 8
    assert xl["form"]["default_size"] == "1024x1024"
    assert xl["form"]["max_edit_images"] == 1
    assert xl["form"]["strength"] == 0.3
    assert xl["form"]["negative_prompt"] == "sdxl_cyberrealistic_simpleneg"


def test_models_loaded_true_only_on_current(monkeypatch):
    from dataclasses import replace

    from flux3.stack import load_stack

    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")
    monkeypatch.setattr("flux3.api.list_stacks", lambda: [klein, other])
    engine = FakeEngine()
    engine.stack_id = "other"
    body = TestClient(create_app(engine)).get("/v1/models").json()
    loaded = {row["id"]: row["loaded"] for row in body["data"]}
    assert loaded == {"flux-3-klein": False, "other": True}


def test_stacks_load_same_id_is_noop_200():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post("/v1/stacks/load", json={"id": "flux-3-klein"})
    assert response.status_code == 200
    assert response.json() == {"id": "flux-3-klein", "status": "ok"}
    assert engine.switch_calls == []


def test_stacks_load_unknown_id_is_404():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/stacks/load", json={"id": "nope"})
    assert response.status_code == 404
    assert response.json()["error"]["type"] == "server_error"
    assert "stack not found" in response.json()["error"]["message"]


def test_stacks_load_broken_target_is_400_not_404(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    (tmp_path / "flux-3-klein.toml").write_text(src.read_text().replace("ngl = 99", 'ngl = "99"', 1))
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/stacks/load", json={"id": "flux-3-klein"})
    assert response.status_code == 400
    body = response.json()["error"]
    assert body["type"] == "invalid_request_error"
    assert "integer" in body["message"]
    assert "ngl" in body["message"]
    assert "stack not found" not in body["message"]


def test_stacks_load_unknown_id_with_broken_sibling_is_404(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    (tmp_path / "flux-3-klein.toml").write_text(src.read_text())
    extra = src.read_text().replace('id = "flux-3-klein"', 'id = "extra"', 1)
    extra = extra.replace("ngl = 99", 'ngl = "99"', 1)
    (tmp_path / "extra.toml").write_text(extra)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/stacks/load", json={"id": "nope"})
    assert response.status_code == 404
    assert "stack not found" in response.json()["error"]["message"]


def test_stacks_load_broken_target_invalid_toml_is_400(tmp_path, monkeypatch):
    (tmp_path / "flux-3-klein.toml").write_text("this is { not valid toml")
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/stacks/load", json={"id": "flux-3-klein"})
    assert response.status_code == 400
    body = response.json()["error"]
    assert body["type"] == "invalid_request_error"
    assert "stack not found" not in body["message"]
    assert "invalid stack file" in body["message"] or "flux-3-klein.toml" in body["message"]


def test_stacks_load_missing_id_is_400():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/stacks/load", json={})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == "id"


def test_stacks_load_non_string_id_is_400():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/stacks/load", json={"id": 1})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "id"


def test_stacks_load_calls_switch_and_returns_200(monkeypatch):
    from dataclasses import replace

    from flux3.stack import load_stack

    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")
    monkeypatch.setattr("flux3.api.list_stacks", lambda: [klein, other])
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post("/v1/stacks/load", json={"id": "other"})
    assert response.status_code == 200
    assert response.json() == {"id": "other", "status": "ok"}
    assert engine.switch_calls == ["other"]
    assert engine.stack_id == "other"
    assert client.get("/health").json() == {"status": "ok", "model": "other"}


def test_stacks_load_503_when_switch_fails(monkeypatch):
    from dataclasses import replace

    from flux3.stack import load_stack

    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")
    monkeypatch.setattr("flux3.api.list_stacks", lambda: [klein, other])

    class FailSwitch(FakeEngine):
        def switch(self, stack_id: str) -> None:
            raise ServerError("child died", status_code=503)

    client = TestClient(create_app(FailSwitch()))
    response = client.post("/v1/stacks/load", json={"id": "other"})
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "server_error"


def test_generate_model_selects_requested_stack():
    engine = FakeEngine()
    engine.switch("cyberrealistic-xl-v10-dmd2")
    with TestClient(create_app(engine)) as client:
        response = client.post(
            "/v1/jobs/images/generations",
            json={"prompt": "x", "model": "flux-3-klein"},
        )
        assert response.status_code == 202
        assert response.json()["stack"] == "flux-3-klein"
        assert _wait_job(client, response.json()["id"])["status"] == "succeeded"
    assert engine.switch_calls == ["cyberrealistic-xl-v10-dmd2", "flux-3-klein"]
    assert engine.generate_calls[0]["steps"] == 16


def test_ignores_authorization_header():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/v1/models", headers={"Authorization": "Bearer sk-test"})
    assert response.status_code == 200


def test_root_serves_html_ui():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "Generate" in body
    assert "Edit" in body
    assert 'id="tab-edit"' in body
    assert 'id="queue"' in body
    assert 'id="gallery"' in body
    assert 'id="drop"' in body
    assert 'id="download-jpeg"' in body
    assert 'aria-label="Download JPG">jpg</a>' in body
    assert '<a id="extend-video" href="#extend-dialog" aria-haspopup="dialog" hidden>extend</a>' in body
    assert 'download="flux3.jpg"' not in body
    assert 'download="flux3.png"' not in body
    assert 'id="download-png"' in body
    assert 'id="result-video"' in body
    assert 'id="video-dialog"' in body
    assert "autoplay" not in body.split('id="result-video"')[1].split(">")[0]
    assert 'id="download-mp4"' in body
    assert 'id="frames-wrap"' in body
    assert 'id="frames"' in body
    assert 'id="tab-ref2v"' in body
    assert 'id="tab-swap"' in body
    assert 'id="tab-longtake"' in body
    assert ">ref2v<" in body
    jpeg_idx = body.find('id="download-jpeg"')
    png_idx = body.find('id="download-png"')
    assert 0 <= jpeg_idx < png_idx
    assert 'id="caption-card"' not in body
    assert 'rel="icon"' in body
    assert 'href="/static/favicon.png"' in body
    assert 'rel="apple-touch-icon"' in body
    assert 'id="col-caption"' in body
    assert 'id="caption-list"' in body
    assert 'id="settings-rail"' in body
    assert 'id="settings-btn"' in body
    assert 'id="captioner-btn"' not in body
    assert 'id="captioner-dialog"' not in body
    ask = body.split('id="quick-ask-dialog"', 1)[1].split('</dialog>', 1)[0]
    assert 'id="quick-ask-title">ASK<' in ask
    chat_pos = ask.index('<section id="quick-ask-chat"')
    chat_end = ask.index('</section>', chat_pos)
    assert 'id="quick-ask-form"' in ask[chat_pos:chat_end]
    assert 'id="quick-ask-upsampler"' not in ask
    upsampler_pos = ask.index('<aside id="captioner-panel" aria-label="Upsampler photo drop area">')
    assert chat_end < upsampler_pos
    captioner = ask[upsampler_pos:ask.index('</aside>', upsampler_pos)]
    assert 'id="extend-dialog"' in body
    assert captioner.index('id="captioner-formats"') < captioner.index('id="captioner-modifier"') < captioner.index('id="captioner-thumbs"')
    assert 'aria-label="Modifier" placeholder="Modifier (e.g. soften the light…)"' in captioner
    assert 'class="tab active" data-caption-format="yaml" aria-pressed="true">yaml</button>' in captioner
    assert 'id="upsampler-title"' not in captioner
    assert 'id="captioner-drop"' not in captioner
    assert 'id="settings-popover"' in body
    assert 'id="settings-dialog"' not in body
    assert 'id="caption-format-presets"' not in body
    assert 'id="theme-presets"' in body
    assert 'data-theme="night"' in body
    assert 'data-theme="unit-01"' in body
    assert 'data-theme="rx-78"' in body
    assert 'title="Prompts"' in body
    assert 'title="Ask"' in body
    assert 'title="Settings"' in body
    assert 'id="col-refs"' in body
    assert 'id="ref-view"' in body
    assert 'id="ref-img"' in body
    assert 'id="ref-caption"' in body
    assert 'title="Refs"' in body
    assert 'id="rail"' in body
    assert 'id="studio-rails"' in body
    assert 'id="settings-rail"' in body
    assert 'id="studio-cols"' in body
    assert 'id="col-live"' in body
    assert 'id="col-edit"' in body
    assert 'id="col-queue"' in body
    assert 'id="col-logs"' in body
    assert 'id="access-log"' in body
    assert 'data-col="logs" title="Logs"' in body
    assert 'id="col-recent"' in body
    assert 'title="Jobs"' in body
    assert 'title="Live"' not in body
    assert 'title="Edit"' in body
    assert 'title="Queue"' in body
    assert 'title="Recent"' in body
    assert ">Jobs<" in body
    rails = body[body.find('id="studio-rails"') : body.find('id="studio-cols"')]
    assert rails.find('id="rail"') < rails.find('id="settings-rail"')
    rail = rails[rails.find('id="rail"') : rails.find('id="settings-rail"')]
    assert rail.find('title="Prompts"') < rail.find('title="Refs"') < rail.find('title="Edit"') < rail.find('title="Jobs"') < rail.find('title="Recent"') < rail.find('title="Queue"')
    assert rail.count('aria-pressed="true"') == 5
    settings = rails[rails.find('id="settings-rail"') :]
    assert settings.index('id="quick-ask-btn"') < settings.index('id="settings-btn"')
    assert 'id="settings-btn"' in settings
    assert 'id="settings-popover"' in settings
    assert "data-caption-format" not in settings
    assert settings.find('data-theme="night"') < settings.find('data-theme="unit-01"') < settings.find('data-theme="rx-78"')
    assert ">night<" in settings
    assert ">unit-01<" in settings
    assert ">rx-78<" in settings
    cols = body[body.find('id="studio-cols"') : body.find("</main>")]
    assert cols.find('id="col-caption"') < cols.find('id="col-refs"') < cols.find('id="col-edit"') < cols.find('id="col-live"') < cols.find('id="col-recent"') < cols.find('id="col-queue"')
    edit_idx = body.find('id="tab-edit"')
    gen_idx = body.find('id="tab-generate"')
    assert 0 <= edit_idx < gen_idx
    edit_snip = body[edit_idx : edit_idx + 80]
    gen_snip = body[gen_idx : gen_idx + 80]
    assert "active" in edit_snip
    assert "active" not in gen_snip
    assert 'id="size-preset"' not in body
    assert 'id="size-presets"' in body
    assert 'id="size-custom"' in body
    custom_snip = body[body.find('id="size-custom"') : body.find('id="size-custom"') + 80]
    assert "hidden" not in custom_snip
    assert 'data-size=""' in body
    assert 'id="size-preset-row"' in body
    assert 'data-size="custom"' in body
    size_block = body[body.find('id="size-presets"') : body.find('id="steps"')]
    assert size_block.find('data-size=""') < size_block.find('id="size-preset-row"') < size_block.find('data-size="custom"')
    assert 'id="size-custom"' in size_block
    assert 'data-size="1024x1024"' not in size_block
    assert 'id="seed-presets"' in body
    seed_block = body[body.find('id="seed-presets"') : body.find('id="lora"')]
    assert 'data-seed=""' in seed_block
    assert 'data-seed="random"' in seed_block
    assert 'data-seed="fixed"' in seed_block
    assert 'id="seed"' in seed_block
    assert seed_block.find("omit") < seed_block.find("random") < seed_block.find("fixed") < seed_block.find('id="seed"')
    assert 'id="stack"' in body
    assert "<select" in body
    header = body[body.find('<header class="studio-header">') : body.find("</header>")]
    assert 0 <= header.find('id="health"') < header.find('id="stack"')
    assert 'id="negative-wrap"' in body
    assert 'id="negative"' in body
    assert 'id="strength-wrap"' in body
    assert 'id="strength"' in body
    assert 'id="drop-hint"' in body
    assert 'id="negative-wrap" hidden' in body
    assert 'id="strength-wrap" hidden' in body
    assert 'id="stack"' in header
    assert 'id="mask-dialog"' in body
    assert 'id="mask-fit"' in body
    assert 'id="mask-canvas"' in body
    assert 'id="mask-invert"' in body
    assert 'id="mask-size"' in body
    assert 'max="256"' in body
    assert 'id="mask-opacity"' in body
    assert 'data-mask-tool="brush"' in body
    assert 'data-mask-tool="erase"' in body
    assert 'data-mask-color="#000000"' in body
    assert 'data-mask-color="#ffffff"' in body
    assert 'data-mask-color="#cc3333"' in body
    assert 'data-mask-color="#808080"' not in body


def test_static_css_served():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/static/style.css")
    assert response.status_code == 200


def test_static_favicon_png_served():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/static/favicon.png")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")
    assert response.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_favicon_ico_served_at_root():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/favicon.ico")
    assert response.status_code == 200
    assert response.headers["content-type"] in {"image/x-icon", "image/vnd.microsoft.icon"}
    assert len(response.content) > 16


def test_studio_css_background():
    css = (Path(__file__).resolve().parents[1] / "src/flux3/static/style.css").read_text()
    assert "#0c0d10" in css
    assert "#c4b5a0" in css
    assert "#caption-card" not in css
    assert ".caption-list" in css
    assert "56px 1fr" in css
    assert ".thumbs .show" in css
    show_css = css.split(".thumbs .show")[1].split("}")[0]
    assert "position: static" in show_css
    assert "width: 100%" in show_css
    assert "grid-template-columns: auto 1fr" in css
    assert ".studio-rails" in css
    assert "flex-direction: column" in css.split(".studio-rails")[1].split("}")[0]
    assert ".settings-rail" in css
    assert ".settings-popover" in css
    assert ".captioner-cols" not in css
    assert "#captioner-thumbs" in css
    assert ".captioner-bar" not in css
    assert "#settings-dialog" not in css
    assert 'data-theme="night"' in css or "html[data-theme=\"night\"]" in css
    assert "html[data-theme=\"unit-01\"]" in css
    assert "html[data-theme=\"rx-78\"]" in css
    assert "#a4db59" in css
    assert "#592563" in css
    assert ".studio-cols" in css
    assert "1fr" in css.split(".studio-cols")[1].split("}")[0]
    assert "@media (max-width: 799px)" not in css
    assert "@media (max-width: 720px)" in css
    mobile = css.split("@media (max-width: 720px)")[1]
    assert "flex-direction: row" in mobile
    assert "flex-direction: column" in mobile
    assert "7.5rem" not in css
    assert ".gallery .slot" in css
    assert ".gallery textarea" in css
    gallery_ta = css.split(".gallery textarea")[1].split("}")[0]
    assert "font-size: inherit" in gallery_ta
    assert "#col-caption" in css
    assert "#col-recent" in css
    cols = css.split("#col-caption,")[1].split("}")[0]
    assert "font-size: 0.75rem" in cols
    assert "56px 1fr auto" in css
    assert "text-overflow: ellipsis" in css
    assert "white-space: nowrap" in css
    assert "li.expanded" in css
    assert ".expand" in css
    assert ".size-btn" in css
    assert ".size-row" in css
    assert ".size-presets { display: grid" in css
    assert ".size-row #seed" in css
    assert "#mask-dialog" in css
    assert 'button[data-mask-color][aria-pressed="true"]' in css
    assert "button[aria-pressed=\"true\"]:not([data-mask-color])" in css
    dialog_css = css.split("#mask-dialog")[1].split("}")[0]
    assert "color-scheme: dark" in dialog_css
    assert ".thumbs .mask" in css
    expanded_ta = css.split(".gallery li.expanded textarea")[1].split("}")[0]
    assert "overflow: hidden" in expanded_ta
    assert ".header-right" in css
    assert "#stack" in css
    stack_css = css.split("#stack")[1].split("}")[0]
    assert "appearance: none" in stack_css
    assert "color-scheme: dark" in stack_css
    assert "-webkit-appearance: none" in stack_css
    assert "min-width: 16rem" in stack_css
    assert "width: 22rem" in stack_css
    assert "height: 2rem" in stack_css
    assert "min-width: 0" not in stack_css
    assert "label[hidden]" in css
    hidden_label = css.split("label[hidden]")[1].split("}")[0]
    assert "display: none" in hidden_label
    assert "#video-dialog" in css
    assert "#result-img.playable" in css
    assert "#col-refs img" in css
    refs_img = css.split("#col-refs img")[1].split("}")[0]
    assert "max-width: 100%" in refs_img


def test_generate_returns_b64_png_and_revised_prompt():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/jobs/images/generations",
        json={"prompt": "a red fox", "seed": 3},
    )
    assert response.status_code == 202
    assert response.headers["location"] == f"/v1/jobs/{response.json()['id']}"
    job = response.json()
    assert job["object"] == "job"
    assert job["kind"] == "generate"
    assert job["id"].startswith("job_")
    done = _wait_job(client, job["id"])
    assert done["status"] == "succeeded"
    body = done["result"]
    jpeg = base64.b64decode(body["data"][0]["b64_json"])
    image = Image.open(BytesIO(jpeg))
    assert image.format == "JPEG"
    assert image.size == (1, 1)
    assert body["data"][0]["revised_prompt"] == "upsampled: a red fox"
    assert body["size"] == "1024x1024"
    assert body["output_format"] == "jpeg"
    assert engine.generate_calls[0]["width"] == 1024
    assert "url" not in body["data"][0]


def test_klein_rejects_negative_prompt():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/jobs/images/generations",
        json={"prompt": "x", "negative_prompt": "blurry"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "negative_prompt"


def test_generate_rejects_strength():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/jobs/images/generations",
        json={"prompt": "x", "strength": 0.4},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "strength"


def test_generate_rejects_n_greater_than_one():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/jobs/images/generations",
        json={"prompt": "x", "n": 2},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "n"
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_generate_503_while_loading():
    client = TestClient(create_app(LoadingEngine()))
    response = client.post(
        "/v1/jobs/images/generations",
        json={"prompt": "x"},
    )
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "server_error"


def test_generate_job_fails_on_pipeline_crash():
    client = TestClient(create_app(BoomEngine()))
    response = client.post("/v1/jobs/images/generations", json={"prompt": "x"})
    assert response.status_code == 202
    done = _wait_job(client, response.json()["id"])
    assert done["status"] == "failed"
    assert done["error"]["message"] == "pipeline crashed"
    assert done["error"]["type"] == "server_error"


def _png_bytes(size=(64, 64)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (0, 255, 0)).save(buf, format="PNG")
    return buf.getvalue()


def _wait_job(client: TestClient, job_id: str, timeout: float = 2.0) -> dict:
    deadline = time.monotonic() + timeout
    body: dict = {}
    while time.monotonic() < deadline:
        response = client.get(f"/v1/jobs/{job_id}")
        assert response.status_code == 200, response.text
        body = response.json()
        if body["status"] in {"succeeded", "failed", "cancelled"}:
            return body
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish: {body}")


def test_edit_accepts_multipart_image():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "make it night"},
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 202
    done = _wait_job(client, response.json()["id"])
    assert engine.edit_calls[0]["n_images"] == 1
    assert engine.edit_calls[0]["width"] is None
    assert done["result"]["data"][0]["revised_prompt"] == "upsampled: make it night"


def test_edit_accepts_image_bracket_name_and_two_files():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "combine"},
        files=[
            ("image[]", ("a.png", _png_bytes(), "image/png")),
            ("image[]", ("b.png", _png_bytes((80, 80)), "image/png")),
        ],
    )
    assert response.status_code == 202
    _wait_job(client, response.json()["id"])
    assert engine.edit_calls[0]["n_images"] == 2


def test_sdxl_edit_rejects_two_images():
    engine = FakeEngine()
    engine.switch("cyberrealistic-xl-v10-dmd2")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "combine"},
        files=[
            ("image[]", ("a.png", _png_bytes(), "image/png")),
            ("image[]", ("b.png", _png_bytes((80, 80)), "image/png")),
        ],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


def test_klein_edit_rejects_strength():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "x", "strength": "0.4"},
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "strength"


def test_sdxl_edit_passes_negative_prompt_and_strength():
    engine = FakeEngine()
    engine.switch("cyberrealistic-xl-v10-dmd2")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "x", "negative_prompt": "blurry", "strength": "0.4"},
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 202
    _wait_job(client, response.json()["id"])
    assert engine.edit_calls[0]["negative_prompt"] == "blurry"
    assert engine.edit_calls[0]["strength"] == 0.4


def test_edit_rejects_more_than_ten_images():
    client = TestClient(create_app(FakeEngine()))
    files = [("image", (f"{i}.png", _png_bytes(), "image/png")) for i in range(11)]
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "x"},
        files=files,
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


def test_edit_accepts_mask_and_invert():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "x", "inpainting_mask_invert": "true"},
        files=[
            ("image", ("a.png", _png_bytes(), "image/png")),
            ("mask", ("m.png", _png_bytes(), "image/png")),
        ],
    )
    assert response.status_code == 202
    _wait_job(client, response.json()["id"])
    call = engine.edit_calls[0]
    assert call["mask"] is not None
    assert call["inpainting_mask_invert"] is True


def test_edit_rejects_unreadable_mask():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "x"},
        files=[
            ("image", ("a.png", _png_bytes(), "image/png")),
            ("mask", ("m.png", b"not-an-image", "image/png")),
        ],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_edit_mask_without_image_is_400():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "x"},
        files=[("mask", ("m.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"


def test_edit_rejects_two_masks():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "x"},
        files=[
            ("image", ("a.png", _png_bytes(), "image/png")),
            ("mask", ("m1.png", _png_bytes(), "image/png")),
            ("mask", ("m2.png", _png_bytes(), "image/png")),
        ],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"


def test_generate_rejects_mask():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/jobs/images/generations",
        json={"prompt": "x", "mask": "nope"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"


def test_edit_requires_image():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/jobs/images/edits", data={"prompt": "x"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


def test_caption_one_image_no_prompt():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert response.json() == {"text": "caption: describe", "model": MODEL_ID}
    assert engine.caption_calls == [{"prompt": "", "n_images": 1, "format": "default"}]


def test_caption_model_is_loaded_stack_id():
    engine = FakeEngine()
    engine.stack_id = "other"
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert response.json()["model"] == "other"


def test_caption_prompt_and_two_images():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        data={"prompt": "what text is on the sign"},
        files=[
            ("image[]", ("a.png", _png_bytes(), "image/png")),
            ("image[]", ("b.png", _png_bytes((80, 80)), "image/png")),
        ],
    )
    assert response.status_code == 200
    assert response.json()["text"] == "caption: what text is on the sign"
    assert engine.caption_calls[0] == {
        "prompt": "what text is on the sign",
        "n_images": 2,
        "format": "default",
    }


def test_caption_requires_image():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/images/captions", data={"prompt": "x"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


def test_caption_rejects_more_than_ten_images():
    client = TestClient(create_app(FakeEngine()))
    files = [("image", (f"{i}.png", _png_bytes(), "image/png")) for i in range(11)]
    response = client.post("/v1/images/captions", files=files)
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


def test_caption_rejects_mask():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/captions",
        files=[
            ("image", ("a.png", _png_bytes(), "image/png")),
            ("mask", ("m.png", _png_bytes(), "image/png")),
        ],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"


def test_caption_503_when_loading():
    client = TestClient(create_app(LoadingEngine()))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "server_error"


def test_caption_500_when_engine_booms():
    client = TestClient(create_app(BoomEngine()))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"


def test_caption_formats_lists_non_default_recipes():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/v1/captions/formats")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert "default" not in body["data"]
    assert "yaml" in body["data"]


def test_caption_format_yaml_is_passed_through():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        data={"prompt": "x", "format": "yaml"},
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert engine.caption_calls[0]["format"] == "yaml"


def test_caption_omitted_format_is_default():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert engine.caption_calls[0]["format"] == "default"


def test_caption_omitted_format_follows_stack_caption_format():
    from dataclasses import replace

    engine = FakeEngine()
    engine.stack = replace(
        engine.stack,
        pup=replace(engine.stack.pup, caption_format="yaml"),
    )
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert engine.caption_calls[0]["format"] == "yaml"


def test_caption_unknown_format_is_400():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/captions",
        data={"format": "nope"},
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "format"


def test_edit_rejects_unreadable_image():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "x"},
        files=[("image", ("a.png", b"not-an-image", "image/png"))],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_generate_passes_lora_to_engine():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/jobs/images/generations",
        json={"prompt": "a fox", "lora": ["film:0.6"]},
    )
    assert response.status_code == 202
    _wait_job(client, response.json()["id"])
    assert engine.generate_calls[0]["loras"][0].name == "film"


def test_edit_form_passes_lora():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/jobs/images/edits",
        data={"prompt": "x", "lora": "film:0.6"},
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 202
    _wait_job(client, response.json()["id"])
    assert engine.edit_calls[0]["loras"][0].name == "film"


def test_get_unknown_job_404():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/v1/jobs/job_missing")
    assert response.status_code == 404
    assert response.json()["error"]["message"] == "job not found"


def test_get_queued_queue_position():
    engine = BlockingEngine()
    client = TestClient(create_app(engine))
    try:
        first = client.post("/v1/jobs/images/generations", json={"prompt": "run"})
        assert first.status_code == 202
        assert engine.entered.wait(2)
        second = client.post("/v1/jobs/images/generations", json={"prompt": "wait"})
        assert second.status_code == 202
        body = client.get(f"/v1/jobs/{second.json()['id']}").json()
        assert body["status"] == "queued"
        assert body["queue_position"] == 0
        engine.release.set()
        _wait_job(client, first.json()["id"])
        _wait_job(client, second.json()["id"])
    finally:
        engine.release.set()


def test_queue_full_returns_429():
    engine = BlockingEngine()
    client = TestClient(create_app(engine))
    try:
        first = client.post("/v1/jobs/images/generations", json={"prompt": "run"})
        assert engine.entered.wait(2)
        for i in range(8):
            r = client.post("/v1/jobs/images/generations", json={"prompt": f"q{i}"})
            assert r.status_code == 202, r.text
        r = client.post("/v1/jobs/images/generations", json={"prompt": "overflow"})
        assert r.status_code == 429
        assert r.headers["retry-after"] == "30"
        assert r.json()["error"]["type"] == "rate_limit_error"
        assert r.json()["error"]["message"] == "queue is full"
        engine.release.set()
    finally:
        engine.release.set()


def test_delete_queued_cancels():
    engine = BlockingEngine()
    client = TestClient(create_app(engine))
    try:
        first = client.post("/v1/jobs/images/generations", json={"prompt": "run"})
        assert engine.entered.wait(2)
        second = client.post("/v1/jobs/images/generations", json={"prompt": "nope"})
        job_id = second.json()["id"]
        deleted = client.delete(f"/v1/jobs/{job_id}")
        assert deleted.status_code == 200
        assert deleted.json()["status"] == "cancelled"
        engine.release.set()
        _wait_job(client, first.json()["id"])
        assert client.get(f"/v1/jobs/{job_id}").json()["status"] == "cancelled"
        assert len(engine.generate_calls) == 1
    finally:
        engine.release.set()


def test_delete_running_conflict():
    engine = BlockingEngine()
    client = TestClient(create_app(engine))
    try:
        first = client.post("/v1/jobs/images/generations", json={"prompt": "run"})
        job_id = first.json()["id"]
        assert engine.entered.wait(2)
        response = client.delete(f"/v1/jobs/{job_id}")
        assert response.status_code == 409
        assert response.json()["error"]["message"] == "job is not queued"
        engine.release.set()
        done = _wait_job(client, job_id)
        assert done["status"] == "succeeded"
    finally:
        engine.release.set()


def test_expired_job_get_404():
    now = [1000.0]
    from flux3.jobs import JobStore

    store = JobStore(ttl_s=10, time_fn=lambda: now[0], id_factory=lambda: "job_ttl")
    client = TestClient(create_app(FakeEngine(), jobs=store))
    response = client.post("/v1/jobs/images/generations", json={"prompt": "x"})
    # worker may complete; force terminal + expire
    job_id = response.json()["id"]
    _wait_job(client, job_id)
    now[0] = 1011.0
    gone = client.get(f"/v1/jobs/{job_id}")
    assert gone.status_code == 404


def test_ui_js_polls_jobs():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "/v1/jobs/" in js
    assert "/v1/jobs" in js
    assert "queued" in js
    assert "running" in js
    assert "dragover" in js or "drop" in js
    assert "DELETE" in js or "method: \"DELETE\"" in js or "method:'DELETE'" in js
    assert "document.addEventListener" in js
    assert "isImageFile" in js
    assert ".png" in js
    assert "if (!file.type || !file.type.startsWith" not in js
    assert "/jpeg" in js
    assert "download-jpeg" in js
    assert "filename_stem" in js
    assert 'stem + ".jpg"' in js
    assert 'stem + ".png"' in js
    assert "showVideo" in js
    assert 'job.kind === "video"' in js
    assert "result-video" in js
    assert "download-mp4" in js
    assert "videoDialog" in js
    assert "showModal" in js
    assert "resultVideo.pause()" in js
    assert "resultVideo.autoplay = false" in js
    assert "/v1/videos/generations" in js
    assert "video_frames" in js
    assert "2000" in js
    assert "waitJob(json.id" not in js
    assert "first_frame" in js
    assert "last_frame" in js
    assert 'mode", "reference"' in js or 'append("mode", "reference")' in js
    assert "ref_image" in js
    assert 'id="tab-ref2v"' in (Path(__file__).resolve().parents[1] / "src/flux3/static/index.html").read_text()
    assert 'id="tab-swap"' in js or 'tab-swap' in (Path(__file__).resolve().parents[1] / "src/flux3/static/index.html").read_text()
    assert "showImage(json.id" not in js
    assert 'download="flux3.jpg"' not in js
    assert "sizeChoice" in js
    assert 'sizeChoice === "custom"' in js
    assert "size-btn" in js
    assert "renderSizePresets" in js
    assert "size-preset-row" in js
    assert "preset_size" in js
    assert "autosizeFromFile" in js
    assert "roundDim" in js
    assert 'setSizeChoice("custom")' in js
    assert "shouldAutosize" in js
    assert 'sizeChoice === "custom"' in js
    assert "cap === 1" in js
    assert "stackForm.strength" in js
    assert 'setSizeChoice("")' in js
    assert 'getElementById("size-preset")' not in js
    assert "seedChoice" in js
    assert "setSeedChoice" in js
    assert 'data-seed="random"' not in js
    assert 'setSeedChoice("fixed")' in js
    assert "getRandomValues" in js
    assert "function seedValue" in js
    assert "data:image/png;base64" not in js
    assert 'model: "flux-3-klein"' not in js
    assert "model: 'flux-3-klein'" not in js


def test_studio_caption_helper_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "/v1/images/captions" in js
    assert 'textContent = "show"' in js or "textContent = 'show'" in js
    assert "captionCache" in js
    assert "encodeURIComponent(format)" in js
    assert "text: modifier ||" in js
    assert "/v1/captions/formats" in js
    assert "setCaptionerFormat" in js
    assert "renderCaptionerFormats" in js
    assert "captioner-modifier" in js
    assert 'data.append("format", "default")' in js
    assert "setCaptionFormat" not in js
    assert "settings-rail" in js
    assert "settings-popover" in js
    assert "openSettingsPopover" in js
    assert "closeSettingsPopover" in js
    assert "addCaptionerFiles" in js
    assert "captionerCaption" in js
    assert "captioner-panel" in js
    assert "window.studioAsk.ensureModel()" in js
    assert "settings-dialog" not in js
    assert "captioner-formats" in js
    assert "formatYamlCaption" in js
    assert "captionEntries" in js
    assert "setTheme" in js
    assert "theme-presets" in js
    assert "unit-01" in js
    assert "rx-78" in js
    assert "flux3.studio.theme.v1" in js
    assert "WeakMap" in js
    assert "selectionStart" in js
    assert "selectionEnd" in js
    assert "mouseup" in js
    assert 'visibleCols.push("caption")' in js
    assert "caption-card" not in js
    assert "model is still loading" in js
    assert "refFiles.includes" in js
    assert "captionCache.delete" not in js
    assert "library.indexOf(file) < 0" in js
    assert "caption" in js
    assert '["refs","edit","live","recent","queue"]' in js


def test_studio_column_rail_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "flux3.studio.columns" in js
    assert '["refs","edit","live","recent","queue"]' in js
    assert '["caption","refs","edit","live","recent","queue","logs"]' in js
    assert "visibleCols" in js
    assert "splice" in js
    assert "push" in js
    assert "length === 1" not in js
    assert "length == 1" not in js
    assert "gridTemplateColumns" in js
    assert "max-width: 720px" in js
    assert "addEventListener(\"change\", applyCols)" in js
    assert '"1fr"' in js
    assert "aria-pressed" in js


def test_studio_recent_gallery_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "slice(0, 48)" not in js
    assert "/v1/jobs/" in js
    assert "/jpeg" in js
    assert "revised_prompt" in js
    assert "mouseup" in js
    assert "selectionStart" in js
    assert "selectionEnd" in js
    assert "className = \"slot\"" in js
    assert "openJob" in js
    assert "addEventListener(\"click\"" in js or "addEventListener('click'" in js
    assert "selectRecent" in js
    assert "previewPinned" in js
    assert "showPreview" in js
    assert "openJob(latest.id)" in js
    assert "resultImg.addEventListener" in js
    assert "JSON.stringify" in js
    assert "_jobsSnap" in js


def test_studio_row_expand_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "galleryExpanded" in js
    assert "captionExpanded" in js
    assert "new Set()" in js
    assert "captionExpanded = new WeakSet()" in js
    assert "stopPropagation" in js
    assert "scrollHeight" in js
    assert "borderTopWidth" in js
    assert "getComputedStyle" in js
    assert "aria-expanded" in js
    assert 'aria-label"' in js or "aria-label'" in js
    assert "classList.add(\"expanded\")" in js or "classList.add('expanded')" in js
    assert "caption-card" not in js
    assert "slice(0, 48)" not in js


def test_studio_refs_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "showRef" in js
    assert "clearRef" in js
    assert 'id === "refs"' not in js
    assert "id === 'refs'" not in js
    assert "refUrl" in js
    assert "refFile" in js
    assert "ref-view" in js
    assert "ref-img" in js
    assert "ref-caption" in js
    assert "createObjectURL" in js
    assert "revokeObjectURL" in js
    assert "showRef(file)" in js
    assert "clearRef()" in js


def test_studio_stack_switcher_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert 'getElementById("stack")' in js
    assert "/v1/models" in js
    assert "/v1/stacks/load" not in js
    assert "applyForm" in js
    assert "modelRows" in js
    assert "serverReachable" in js
    assert "negative_prompt" in js
    assert "max_edit_images" in js
    assert "default_size" in js
    assert "drop-hint" in js
    assert 'healthEl.textContent = "ok"' in js
    assert '" · " + json.model' not in js
    assert 'healthEl.textContent = "ok" + model' not in js
    assert 'model: "flux-3-klein"' not in js
    assert "setHealthPoll" in js
    assert "json?.model" in js
    assert "jobInFlight" in js
    assert "applySeq" in js


def test_studio_per_stack_form_bag_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "flux3.studio.forms.v1" in js
    assert "function snapshotStack" in js
    assert "seedChoice" in js
    assert "function overlayForm" in js
    assert "function pinLibrary" in js
    assert "library" in js
    assert "drops[" in js or "drops =" in js


def test_studio_mask_popup_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "mask-dialog" in js
    assert "openMaskDialog" in js
    assert 'strengthEl.value = "1"' in js
    assert "layoutMaskFit" in js
    assert "maskPngBlob" in js
    assert "inpainting_mask_invert" in js
    assert "data-mask-color" in js
    assert "mask-size" in js
    assert "Math.min(256" in js
    assert "mask-opacity" in js
    assert "flux3.studio.mask-brush.v1" in js
    assert "blitStroke" in js
    assert "createRadialGradient" not in js
    assert "shadowBlur" not in js
    assert 'event.key === "b"' in js
    assert 'event.key === "e"' in js
    assert 'event.key === "["' in js
    assert 'event.key === "]"' in js
    assert 'event.key === "{"' in js
    assert 'event.key === "}"' in js
    assert "Number.isFinite(parsed)" in js
    assert "maskInvert" in js
    assert "maskInvertDraft" in js
    assert "undoMask" in js
    assert "redoMask" in js
    assert "event.metaKey" in js
    assert "event.ctrlKey" in js
    assert 'event.code === "KeyZ"' in js


def test_list_jobs_metadata_newest_first():
    now = [1000.0]
    seq = {"n": 0}

    def ids() -> str:
        seq["n"] += 1
        return f"job_{seq['n']}"

    from flux3.jobs import JobStore

    store = JobStore(id_factory=ids, time_fn=lambda: now[0])
    client = TestClient(create_app(FakeEngine(), jobs=store))
    first = client.post("/v1/jobs/images/generations", json={"prompt": "old"})
    assert first.status_code == 202
    now[0] = 1001.0
    second = client.post("/v1/jobs/images/generations", json={"prompt": "new"})
    assert second.status_code == 202
    _wait_job(client, first.json()["id"])
    _wait_job(client, second.json()["id"])
    response = client.get("/v1/jobs")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    prompts = [item["prompt"] for item in body["data"]]
    assert prompts[0] == "new"
    assert prompts[1] == "old"
    assert body["data"][0]["revised_prompt"] == "upsampled: new"
    assert body["data"][1]["revised_prompt"] == "upsampled: old"
    assert all(item["result"] is None for item in body["data"])
    raw = json.dumps(body)
    assert "b64_json" not in raw
    detail = client.get(f"/v1/jobs/{second.json()['id']}")
    assert detail.status_code == 200
    assert "b64_json" in detail.json()["result"]["data"][0]


def test_list_jobs_includes_queued():
    engine = BlockingEngine()
    client = TestClient(create_app(engine))
    try:
        first = client.post("/v1/jobs/images/generations", json={"prompt": "run"})
        assert engine.entered.wait(2)
        second = client.post("/v1/jobs/images/generations", json={"prompt": "wait"})
        body = client.get("/v1/jobs").json()
        statuses = {item["id"]: item["status"] for item in body["data"]}
        assert statuses[first.json()["id"]] == "running"
        assert statuses[second.json()["id"]] == "queued"
        assert body["data"][0]["result"] is None
        assert all(item["revised_prompt"] is None for item in body["data"])
    finally:
        engine.release.set()


def test_list_jobs_failed_revised_prompt_null():
    client = TestClient(create_app(BoomEngine()))
    posted = client.post("/v1/jobs/images/generations", json={"prompt": "x"})
    assert posted.status_code == 202
    done = _wait_job(client, posted.json()["id"])
    assert done["status"] == "failed"
    listed = client.get("/v1/jobs").json()["data"]
    assert listed[0]["id"] == posted.json()["id"]
    assert listed[0]["prompt"] == "x"
    assert listed[0]["revised_prompt"] is None
    assert listed[0]["result"] is None


def test_job_jpeg_and_png_file_routes():
    client = TestClient(create_app(FakeEngine()))
    posted = client.post("/v1/jobs/images/generations", json={"prompt": "fox"})
    job_id = posted.json()["id"]
    done = _wait_job(client, job_id)
    stem = done["filename_stem"]
    assert stem == filename_stem(done["id"], done["created"])
    jpeg_b64 = base64.b64decode(done["result"]["data"][0]["b64_json"])
    assert done["result"]["output_format"] == "jpeg"
    assert jpeg_b64.startswith(b"\xff\xd8\xff")

    jpeg = client.get(f"/v1/jobs/{job_id}/jpeg")
    assert jpeg.status_code == 200
    assert jpeg.headers["content-type"].startswith("image/jpeg")
    assert f'filename="{stem}.jpg"' in jpeg.headers["content-disposition"]
    assert "inline" in jpeg.headers["content-disposition"]
    comment = Image.open(BytesIO(jpeg.content)).info.get("comment")
    if isinstance(comment, bytes):
        comment = comment.decode("utf-8", "replace")
    assert "prompt=fox" in comment
    assert "stack=flux-3-klein" in comment
    assert "kind=generate" in comment

    png = client.get(f"/v1/jobs/{job_id}/png")
    assert png.status_code == 200
    assert png.headers["content-type"].startswith("image/png")
    assert f'filename="{stem}.png"' in png.headers["content-disposition"]
    assert "attachment" in png.headers["content-disposition"]
    assert png.content.startswith(b"\x89PNG")
    png_info = Image.open(BytesIO(png.content))
    png_comment = png_info.info.get("Comment") or png_info.text.get("Comment")
    assert "prompt=fox" in png_comment
    assert "kind=generate" in png_comment

    json_job = client.get(f"/v1/jobs/{job_id}")
    assert json_job.json()["result"]["output_format"] == "jpeg"
    assert json_job.json()["result"]["data"][0]["b64_json"] == done["result"]["data"][0]["b64_json"]


def test_job_jpeg_unknown_404():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/v1/jobs/job_missing/jpeg")
    assert response.status_code == 404
    assert response.json()["error"]["message"] == "job not found"


def test_job_png_unknown_404():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/v1/jobs/job_missing/png")
    assert response.status_code == 404
    assert response.json()["error"]["message"] == "job not found"


def test_job_jpeg_queued_409():
    engine = BlockingEngine()
    client = TestClient(create_app(engine))
    try:
        first = client.post("/v1/jobs/images/generations", json={"prompt": "run"})
        assert engine.entered.wait(2)
        second = client.post("/v1/jobs/images/generations", json={"prompt": "wait"})
        queued_id = second.json()["id"]
        jpeg = client.get(f"/v1/jobs/{queued_id}/jpeg")
        assert jpeg.status_code == 409
        assert jpeg.json()["error"]["message"] == "job has no image"
        png = client.get(f"/v1/jobs/{queued_id}/png")
        assert png.status_code == 409
        assert png.json()["error"]["message"] == "job has no image"
        engine.release.set()
        _wait_job(client, first.json()["id"])
        _wait_job(client, queued_id)
    finally:
        engine.release.set()


def test_job_jpeg_failed_409():
    client = TestClient(create_app(BoomEngine()))
    posted = client.post("/v1/jobs/images/generations", json={"prompt": "x"})
    job_id = posted.json()["id"]
    done = _wait_job(client, job_id)
    assert done["status"] == "failed"
    jpeg = client.get(f"/v1/jobs/{job_id}/jpeg")
    assert jpeg.status_code == 409
    assert jpeg.json()["error"]["message"] == "job has no image"
    png = client.get(f"/v1/jobs/{job_id}/png")
    assert png.status_code == 409
    assert png.json()["error"]["message"] == "job has no image"


def test_video_generate_returns_webm_job():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "a fox trots through snow"},
    )
    assert response.status_code == 202
    job = response.json()
    assert job["kind"] == "video"
    done = _wait_job(client, job["id"])
    assert done["status"] == "succeeded"
    body = done["result"]
    assert body["output_format"] == "mp4"
    assert body["mime_type"] == "video/mp4"
    assert body["size"] == "1312x736"
    assert body["frame_count"] == 192
    raw = client.get(f"/v1/jobs/{job['id']}/video")
    assert raw.status_code == 200
    assert raw.content == b"webm-fixture"
    assert "mp4" in raw.headers["content-type"]
    jpeg = client.get(f"/v1/jobs/{job['id']}/jpeg")
    assert jpeg.status_code == 200
    assert jpeg.headers["content-type"].startswith("image/jpeg")
    comment = Image.open(BytesIO(jpeg.content)).info.get("comment")
    if isinstance(comment, bytes):
        comment = comment.decode("utf-8", "replace")
    assert "prompt=a fox trots through snow" in comment
    assert "kind=generate" in comment
    png = client.get(f"/v1/jobs/{job['id']}/png")
    assert png.status_code == 409


def test_video_aligns_216_frames():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "fox", "video_frames": 216},
    )
    done = _wait_job(client, response.json()["id"])
    assert done["status"] == "succeeded"
    assert engine.video_calls[0]["frames"] == 226


def test_video_rejects_4_frames():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "fox", "video_frames": 4},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "video_frames"


def test_video_rejects_init_image():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "fox", "init_image": "x"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "init_image"


def test_video_on_klein_is_400():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "fox"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "family"


def test_video_comfy_multipart_first_last():
    engine = FakeEngine()
    engine.switch("10eros-max-turbo-beta7")
    client = TestClient(create_app(engine))
    first = tiny_png_bytes()
    last = tiny_png_bytes()
    response = client.post(
        "/v1/videos/generations",
        data={"prompt": "a tiger in a forest", "size": "1920x1080", "video_frames": "56"},
        files={
            "first_frame": ("first.png", first, "image/png"),
            "last_frame": ("last.png", last, "image/png"),
        },
    )
    assert response.status_code == 202
    done = _wait_job(client, response.json()["id"])
    assert done["status"] == "succeeded"
    call = engine.video_calls[0]
    assert call["first_frame"] == (1, 1)
    assert call["last_frame"] == (1, 1)
    assert call["width"] == 1920
    assert call["height"] == 1088


def test_video_jpeg_body_is_400_not_500():
    engine = FakeEngine()
    engine.switch("10eros-max-turbo-beta7")
    client = TestClient(create_app(engine))
    jpeg = tiny_jpeg_bytes()
    response = client.post(
        "/v1/videos/generations",
        content=jpeg,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "body"


def test_video_comfy_multipart_reference_stills():
    engine = FakeEngine()
    engine.switch("10eros-max-turbo-beta7")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        data={"prompt": "a girl dances", "mode": "reference", "size": "1920x1080"},
        files=[
            ("ref_image", ("a.png", tiny_png_bytes(), "image/png")),
            ("ref_image", ("b.png", tiny_png_bytes(), "image/png")),
        ],
    )
    assert response.status_code == 202
    done = _wait_job(client, response.json()["id"])
    assert done["status"] == "succeeded"
    call = engine.video_calls[0]
    assert call["mode"] == "reference"
    assert call["ref_images"] == [(1, 1), (1, 1)]
    assert call["first_frame"] is None


def test_video_reference_without_stills_is_400():
    engine = FakeEngine()
    engine.switch("10eros-max-turbo-beta7")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "a girl dances", "mode": "reference"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "ref_image"


def test_video_h3v_rejects_first_frame_file():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        data={"prompt": "fox"},
        files={"first_frame": ("first.png", tiny_png_bytes(), "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "first_frame"


def test_video_on_comfy_stack_is_202():
    engine = FakeEngine()
    engine.switch("10eros-max-turbo-beta7")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "a fox trots through snow"},
    )
    assert response.status_code == 202
    done = _wait_job(client, response.json()["id"])
    assert done["status"] == "succeeded"
    assert done["kind"] == "video"
    assert engine.video_calls[0]["frames"] == 56
    assert engine.video_calls[0]["width"] == 1920
    assert engine.video_calls[0]["height"] == 1088
    assert engine.video_calls[0]["loras"] == ()
    jpeg = client.get(f"/v1/jobs/{response.json()['id']}/jpeg")
    assert jpeg.status_code == 200
    result = done["result"]
    assert "b64_json" not in json.dumps(result)
    assert "poster_b64" not in result
    assert result["data"][0]["revised_prompt"] == "a fox trots through snow"
    video = client.get(f"/v1/jobs/{response.json()['id']}/video")
    assert video.status_code == 200
    assert video.headers["content-type"].startswith("video/mp4")


@pytest.mark.parametrize("multipart", [False, True])
def test_video_comfy_forwards_seedreamstyle_lora(multipart):
    engine = FakeEngine()
    engine.switch("10eros-max-turbo-beta7")
    client = TestClient(create_app(engine))
    name = "Seedreamstyle_H3_Resume_6K.safetensors"
    fields = {"prompt": "seedreamstyle. A fox in snow", "lora": f"{name}:0.5", "refiner_steps": 4}
    if multipart:
        response = client.post(
            "/v1/videos/generations", data=fields,
            files={"first_frame": ("first.png", tiny_png_bytes(), "image/png")},
        )
    else:
        response = client.post("/v1/videos/generations", json=fields)
    assert response.status_code == 202
    done = _wait_job(client, response.json()["id"])
    assert done["status"] == "succeeded"
    spec, = engine.video_calls[0]["loras"]
    assert engine.video_calls[0]["refiner_steps"] == 4
    assert (spec.name, spec.strength) == (name, 0.5)
    assert done["result"]["data"][0]["revised_prompt"] == fields["prompt"]


@pytest.mark.parametrize("value", [0, 13, True, 3.5, "3"])
def test_video_rejects_invalid_refiner_steps(value):
    engine = FakeEngine()
    engine.switch("10eros-max-turbo-beta7")
    client = TestClient(create_app(engine))
    response = client.post("/v1/videos/generations", json={"prompt": "fox", "refiner_steps": value})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "refiner_steps"
    assert not engine.video_calls


def test_image_generate_on_comfy_is_400():
    engine = FakeEngine()
    engine.switch("10eros-max-turbo-beta7")
    client = TestClient(create_app(engine))
    response = client.post("/v1/jobs/images/generations", json={"prompt": "fox"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "family"


def test_image_generate_on_h3v_is_400():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/jobs/images/generations",
        json={"prompt": "fox"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "family"

