from __future__ import annotations

import asyncio
import base64
import json
import re

from contextlib import suppress
import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from flux3.errors import InvalidRequestError, ServerError, error_body
from flux3.stack import MayaStack

_MAX_BODY = 16 * 1024 * 1024
_IMAGE_DATA = re.compile(r"data:image/(?:png|jpeg|webp);base64,([A-Za-z0-9+/]+={0,2})", re.ASCII)
_OPTIONS = {"model", "messages", "stream", "max_tokens", "max_completion_tokens", "temperature",
            "top_p", "reasoning_effort", "stream_options", "n"}


def _invalid(field: str, message: str) -> InvalidRequestError:
    return InvalidRequestError(message, param=field)


async def read_chat(request: Request, stack: MayaStack) -> dict:
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > _MAX_BODY:
            raise ServerError("chat request exceeds 16 MiB", status_code=413)
        raw.extend(chunk)
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise _invalid("body", "chat body must be a JSON object") from exc
    if not isinstance(payload, dict):
        raise _invalid("body", "chat body must be a JSON object")
    for key in payload.keys() - _OPTIONS:
        raise _invalid(key, f"{key} is not supported")
    if payload.get("model", stack.id) != stack.id:
        raise _invalid("model", f"load or request {stack.id}")
    stream = payload.get("stream", False)
    if type(stream) is not bool:
        raise _invalid("stream", "stream must be a boolean")
    if type(payload.get("n", 1)) is not int or payload.get("n", 1) != 1:
        raise _invalid("n", "n must be 1")
    payload.pop("n", None)
    for key in ("temperature", "top_p"):
        if key in payload:
            value = payload[key]
            if type(value) not in (int, float) or not 0 <= value <= (2 if key == "temperature" else 1):
                raise _invalid(key, f"invalid {key}")
    if "reasoning_effort" in payload and payload["reasoning_effort"] not in (
        "none", "minimal", "low", "medium", "high", "xhigh", "max", "auto",
    ):
        raise _invalid("reasoning_effort", "invalid reasoning_effort")
    if "stream_options" in payload:
        options = payload["stream_options"]
        if not stream or not isinstance(options, dict) or options.keys() - {"include_usage"} or (
            type(options.get("include_usage", False)) is not bool
        ):
            raise _invalid("stream_options", "stream_options accepts include_usage with streaming")
    if "max_tokens" in payload and "max_completion_tokens" in payload:
        raise _invalid("max_tokens", "provide only one token limit")
    limit = payload.pop("max_completion_tokens", payload.get("max_tokens", 512))
    if type(limit) is not int or not 1 <= limit < stack.context:
        raise _invalid("max_tokens", f"token limit must be between 1 and {stack.context - 1}")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > 128:
        raise _invalid("messages", "messages must contain 1 to 128 messages")
    image_count = 0
    for message in messages:
        if not isinstance(message, dict) or message.keys() != {"role", "content"}:
            raise _invalid("messages", "each message must have role and content")
        role, content = message["role"], message["content"]
        if role not in ("system", "user", "assistant"):
            raise _invalid("messages", "supported roles are system, user and assistant")
        if isinstance(content, str) and content.strip():
            continue
        if not isinstance(content, list) or not content or len(content) > 32:
            raise _invalid("messages", "content must be text or a list of 1 to 32 parts")
        for part in content:
            if not isinstance(part, dict):
                raise _invalid("messages", "invalid content part")
            if part.get("type") == "text" and part.keys() == {"type", "text"} and isinstance(part["text"], str):
                continue
            if part.get("type") != "image_url" or part.keys() != {"type", "image_url"} or role != "user":
                raise _invalid("messages", "only text and user image_url parts are supported")
            image = part["image_url"]
            if not isinstance(image, dict) or image.keys() - {"url", "detail"} or image.get("detail", "auto") not in (
                "auto", "low", "high",
            ):
                raise _invalid("messages", "invalid image_url object")
            url = image.get("url")
            match = _IMAGE_DATA.fullmatch(url) if isinstance(url, str) else None
            if match is None:
                raise _invalid("messages", "image_url must be an inline base64 PNG, JPEG or WebP")
            try:
                base64.b64decode(match[1], validate=True)
            except ValueError as exc:
                raise _invalid("messages", "invalid base64 image") from exc
            image_count += 1
            if image_count > 4:
                raise _invalid("messages", "at most four images are allowed")
    payload.update(model=stack.id, stream=stream, max_tokens=limit)
    return payload


class MayaChatResponse(Response):
    """Relay one completion while monitoring disconnects, including during backend prefill."""

    def __init__(self, url: str, payload: dict):
        super().__init__()
        self.url = url
        self.payload = payload

    async def __call__(self, scope, receive, send):
        async def watch_disconnect():
            while (await receive())["type"] != "http.disconnect":
                pass

        disconnect = asyncio.create_task(watch_disconnect())
        relay = asyncio.create_task(self._relay(scope, receive, send))
        try:
            await asyncio.wait((relay, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if relay.done():
                await relay
            else:
                await disconnect
        finally:
            for task in (relay, disconnect):
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

    async def _relay(self, scope, receive, send):
        started = False
        try:
            async with asyncio.timeout(180), httpx.AsyncClient(
                timeout=httpx.Timeout(90, connect=3), trust_env=False,
            ) as client:
                async with client.stream("POST", f"{self.url}/v1/chat/completions", json=self.payload) as upstream:
                    if upstream.status_code in (400, 413, 422):
                        body = json.loads(await upstream.aread())
                        error = body.get("error", {}) if isinstance(body, dict) else {}
                        message = error.get("message") if isinstance(error, dict) else None
                        raise _invalid("messages", message if isinstance(message, str) else "Maya rejected the request")
                    if upstream.status_code != 200:
                        raise ServerError("Maya backend is unavailable", status_code=502)
                    if not self.payload["stream"]:
                        body = json.loads(await upstream.aread())
                        if not isinstance(body, dict) or not isinstance(body.get("choices"), list):
                            raise ValueError("invalid completion")
                        body["model"] = self.payload["model"]
                        await JSONResponse(body)(scope, receive, send)
                        return
                    if upstream.headers.get("content-type", "").split(";", 1)[0] != "text/event-stream":
                        raise ServerError("Maya returned an invalid stream", status_code=502)
                    await send({"type": "http.response.start", "status": 200, "headers": [
                        (b"content-type", b"text/event-stream"), (b"cache-control", b"no-cache"),
                        (b"x-accel-buffering", b"no"),
                    ]})
                    started = True
                    async for line in upstream.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})
                            return
                        chunk = json.loads(data)
                        if not isinstance(chunk, dict):
                            raise ValueError("invalid completion chunk")
                        if "model" in chunk:
                            chunk["model"] = self.payload["model"]
                        await send({"type": "http.response.body", "body": _sse(chunk), "more_body": True})
                    raise ServerError("Maya stream ended before completion", status_code=502)
        except (TimeoutError, httpx.TimeoutException):
            error = ServerError("Maya chat timed out", status_code=504)
        except (httpx.HTTPError, ValueError, TypeError):
            error = ServerError("Maya returned an invalid response or disconnected", status_code=502)
        except (InvalidRequestError, ServerError) as exc:
            error = exc
        if started:
            await send({"type": "http.response.body", "body": _sse(error_body(error))})
        else:
            await JSONResponse(error_body(error), status_code=error.status_code)(scope, receive, send)


def _sse(data: dict) -> bytes:
    return b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n"
