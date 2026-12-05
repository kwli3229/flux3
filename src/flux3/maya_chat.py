from __future__ import annotations

import asyncio
import base64
import json
import re

from contextlib import AsyncExitStack, nullcontext
import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from flux3.errors import Flux3Error, InvalidRequestError, ServerError, error_body
from flux3.stack import MayaStack
from flux3.chat_media import validate_part

_MAX_BODY = 40 * 1024 * 1024
_IMAGE_DATA = re.compile(r"data:image/(?:png|jpeg|webp);base64,([A-Za-z0-9+/]+={0,2})", re.ASCII)
_OPTIONS = {"model", "messages", "stream", "max_tokens", "max_completion_tokens", "temperature",
            "top_p", "reasoning_effort", "stream_options", "n", "tools", "tool_choice"}
_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _invalid(field: str, message: str) -> InvalidRequestError:
    return InvalidRequestError(message, param=field)


def _tool_name(value: object) -> bool:
    return isinstance(value, str) and _TOOL_NAME.fullmatch(value) is not None


def _validate_tools(payload: dict) -> None:
    tools = payload.get("tools", [])
    if not isinstance(tools, list) or len(tools) > 128:
        raise _invalid("tools", "tools must be a list of at most 128 functions")
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.keys() != {"type", "function"} or tool["type"] != "function":
            raise _invalid("tools", "only function tools are supported")
        func = tool["function"]
        if not isinstance(func, dict) or func.keys() - {"name", "description", "parameters", "strict"}:
            raise _invalid("tools", "invalid function definition")
        name = func.get("name")
        if not _tool_name(name) or name in names:
            raise _invalid("tools", "function names must be valid and unique")
        if not isinstance(func.get("description", ""), str) or not isinstance(func.get("parameters", {}), dict):
            raise _invalid("tools", "function description must be text and parameters must be a JSON schema object")
        if func.get("strict", False) is not False:
            raise _invalid("tools", "strict function schemas are not supported")
        names.add(name)
    choice = payload.get("tool_choice", "auto")
    if choice in ("auto", "none") or (choice == "required" and names):
        return
    if isinstance(choice, dict) and choice.keys() == {"type", "function"} and choice["type"] == "function":
        function = choice["function"]
        if isinstance(function, dict) and function.keys() == {"name"}:
            name = function["name"]
            if _tool_name(name) and name in names:
                return
    raise _invalid("tool_choice", "choose auto, none, required with tools, or a declared function")


def _add_tool_calls(calls: object, pending: set[str]) -> None:
    if not isinstance(calls, list) or not 1 <= len(calls) <= 128:
        raise _invalid("messages", "tool_calls must contain 1 to 128 function calls")
    for call in calls:
        if not isinstance(call, dict) or call.keys() != {"id", "type", "function"} or call["type"] != "function":
            raise _invalid("messages", "invalid assistant function call")
        call_id, func = call["id"], call["function"]
        if not isinstance(call_id, str) or not call_id.strip() or len(call_id) > 256 or call_id in pending:
            raise _invalid("messages", "tool call IDs must be nonempty and unique within the turn")
        if (not isinstance(func, dict) or func.keys() != {"name", "arguments"}
                or not _tool_name(func["name"]) or not isinstance(func["arguments"], str)):
            raise _invalid("messages", "function calls require a name and JSON arguments string")
        try:
            args = json.loads(func["arguments"])
        except (ValueError, RecursionError) as exc:
            raise _invalid("messages", "tool call arguments must be a JSON object string") from exc
        if not isinstance(args, dict):
            raise _invalid("messages", "tool call arguments must be a JSON object string")
        pending.add(call_id)


async def read_chat_body(request: Request) -> dict:
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > _MAX_BODY:
            raise ServerError("chat request exceeds 40 MiB", status_code=413)
        raw.extend(chunk)
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise _invalid("body", "chat body must be a JSON object") from exc
    if not isinstance(payload, dict):
        raise _invalid("body", "chat body must be a JSON object")
    return payload


def validate_chat(payload: dict, stack: MayaStack) -> dict:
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
    if not isinstance(messages, list) or not messages:
        raise _invalid("messages", "messages must be a non-empty list")
    _validate_tools(payload)
    image_count = 0
    media_count = 0
    pending: set[str] = set()
    for message in messages:
        if not isinstance(message, dict):
            raise _invalid("messages", "each message must be an object")
        role, content = message.get("role"), message.get("content")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if (message.keys() != {"role", "content", "tool_call_id"}
                    or not isinstance(call_id, str) or call_id not in pending):
                raise _invalid("messages", "tool result must match a pending assistant tool call")
            pending.remove(call_id)
            if isinstance(content, str):
                continue
        else:
            if pending:
                raise _invalid("messages", "assistant tool calls must be followed by their results")
            if role not in ("system", "user", "assistant"):
                raise _invalid("messages", "unsupported message role")
            fields = {"role", "content"}
            if role == "assistant":
                fields |= {"tool_calls", "reasoning_content"}
                if "reasoning_content" in message and not isinstance(message["reasoning_content"], str):
                    raise _invalid("messages", "reasoning_content must be text")
            if message.keys() - fields:
                raise _invalid("messages", "unsupported message fields")
            if "tool_calls" in message:
                _add_tool_calls(message["tool_calls"], pending)
                if content is None or content == "":
                    continue
        if isinstance(content, str) and content.strip():
            continue
        if not isinstance(content, list) or not content or len(content) > 32:
            raise _invalid("messages", "content must be text or a list of 1 to 32 parts")
        for part in content:
            if not isinstance(part, dict):
                raise _invalid("messages", "invalid content part")
            if part.get("type") == "text" and part.keys() == {"type", "text"} and isinstance(part["text"], str):
                continue
            if validate_part(part, role, stack):
                media_count += 1
                if media_count > 4:
                    raise _invalid("messages", "at most four video/audio parts are allowed")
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
    if pending:
        raise _invalid("messages", "missing tool results for assistant calls")
    payload.update(model=stack.id, stream=stream, max_tokens=limit)
    return payload


class MayaChatResponse(Response):
    """Relay one completion while monitoring disconnects, including during backend prefill."""

    def __init__(self, url: str, payload: dict, *, context: int = 8192, backend_guard=None):
        super().__init__()
        self.url = url
        self.payload = payload
        self.backend_guard = backend_guard if backend_guard is not None else nullcontext()
        self.read_timeout = 300 if context > 8192 else 90
        self.total_timeout = 600 if context > 8192 else 180

    async def __call__(self, scope, receive, send):
        try:
            async with AsyncExitStack() as guards:
                if hasattr(self.backend_guard, "__aenter__"):
                    self.url = await guards.enter_async_context(self.backend_guard)
                else:
                    guards.enter_context(self.backend_guard)
                await self._respond(scope, receive, send)
        except Flux3Error as exc:
            await JSONResponse(error_body(exc), status_code=exc.status_code)(scope, receive, send)

    async def _respond(self, scope, receive, send):
        await relay_until_disconnect(self._relay(scope, receive, send), receive)

    async def _relay(self, scope, receive, send):
        started = False
        try:
            async with asyncio.timeout(self.total_timeout), httpx.AsyncClient(
                timeout=httpx.Timeout(self.read_timeout, connect=3), trust_env=False,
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


async def relay_until_disconnect(response, receive):
    async def watch_disconnect():
        while (await receive())["type"] != "http.disconnect":
            pass

    relay = asyncio.create_task(response)
    disconnect = asyncio.create_task(watch_disconnect())
    try:
        await asyncio.wait((relay, disconnect), return_when=asyncio.FIRST_COMPLETED)
        await (relay if relay.done() else disconnect)
    finally:
        for task in (relay, disconnect):
            if not task.done():
                task.cancel()
        await asyncio.gather(relay, disconnect, return_exceptions=True)


def _sse(data: dict) -> bytes:
    return b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n"
