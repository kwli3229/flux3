import json

import httpx
import pytest
from PIL import Image

from flux3.errors import ServerError
from flux3.pup_client import PupClient
from flux3.stack import load_stack

PROMPTS = {"t2i": "T2I SYSTEM", "i2i": "I2I SYSTEM"}
KLEIN = load_stack("flux-3-klein")


def _client(handler) -> PupClient:
    transport = httpx.MockTransport(handler)
    return PupClient(
        "http://127.0.0.1:9",
        prompts=PROMPTS,
        max_tokens=KLEIN.pup.max_tokens,
        presence_penalty=KLEIN.pup.presence_penalty,
        i2i_scaffold=KLEIN.pup.i2i_scaffold,
        http=httpx.Client(transport=transport, base_url="http://127.0.0.1:9"),
    )


def test_t2i_sends_system_prompt_thinking_off():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "a long caption"}}]},
        )

    text = _client(handler).upsample("a fox")
    assert text == "a long caption"
    assert captured["url"].endswith("/v1/chat/completions")
    body = captured["body"]
    assert body["messages"][0] == {"role": "system", "content": "T2I SYSTEM"}
    assert body["messages"][1] == {"role": "user", "content": "a fox"}
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    assert body["temperature"] == 0
    assert body["presence_penalty"] == 1.5
    assert body["max_tokens"] == 3584


def test_i2i_attaches_images_and_scaffold():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "edit caption"}}]},
        )

    img = Image.new("RGB", (8, 8), (1, 2, 3))
    text = _client(handler).upsample("make it night", images=[img])
    assert text == "edit caption"
    body = captured["body"]
    assert body["messages"][0]["content"] == "I2I SYSTEM"
    user = body["messages"][1]["content"]
    assert isinstance(user, list)
    assert user[0]["type"] == "image_url"
    assert user[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert user[-1]["type"] == "text"
    assert "User request: make it night" in user[-1]["text"]


def test_upsample_user_override_skips_scaffold():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "yaml out"}}]},
        )

    img = Image.new("RGB", (8, 8), (1, 2, 3))
    text = _client(handler).upsample(
        "manga to live action",
        images=[img],
        system="YAML SYSTEM",
        user="Modification: manga to live action\nWrite the YAML as the resulting scene.",
    )
    assert text == "yaml out"
    user = captured["body"]["messages"][1]["content"]
    assert user[-1]["text"].startswith("Modification: manga to live action")
    assert "the first image" not in user[-1]["text"]
    assert "User request:" not in user[-1]["text"]


def test_upsample_system_override_on_i2i():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "yaml out"}}]},
        )

    img = Image.new("RGB", (8, 8), (1, 2, 3))
    text = _client(handler).upsample("make it night", images=[img], system="YAML SYSTEM")
    assert text == "yaml out"
    assert captured["body"]["messages"][0]["content"] == "YAML SYSTEM"


def test_empty_caption_is_500():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]})

    with pytest.raises(ServerError) as exc:
        _client(handler).upsample("x")
    assert exc.value.status_code == 500
