from __future__ import annotations

import asyncio
import base64
import json
import logging
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from flux3.access_log import AccessLogBuffer
from flux3.captions import list_caption_formats, load_caption_format
from flux3.checkpoints import load_checkpoint
from flux3.longtake_api import parse_extension
from flux3.source import SourceStore
from flux3.video_job_records import read_record, source_poster
from flux3.constants import MAX_EDIT_IMAGES, MODEL_ID
from flux3.engine import Engine
from flux3.errors import Flux3Error, InvalidRequestError, RateLimitError, ServerError, error_body
from flux3.filenames import filename_stem
from flux3.metadata import format_export_comment, stamp_jpeg_comment, stamp_mp4_comment, stamp_png_comment
from flux3.jpeg import png_to_jpeg
from flux3.jobs import Job, JobStore
from flux3 import prop3d
from flux3.schemas import _as_bool, parse_image_request, parse_video_request
from flux3.maya_chat import MayaChatResponse, read_chat_body, validate_chat, relay_until_disconnect
from flux3.stack import INKLING_BASALT_STACK, MayaStack, Stack, list_stacks, load_stack, stack_form


def _stack_id(engine: Engine) -> str:
    return getattr(engine, "stack_id", MODEL_ID)


def _require_ready(engine: Engine) -> None:
    if not engine.is_ready():
        raise ServerError("model is still loading", status_code=503)


def _maya_capabilities(stack: MayaStack) -> dict:
    modalities = ["text", "image"]
    if stack.engine == "basalt":
        if stack.basalt.video:
            modalities.append("video")
        modalities.append("audio")
    return {"input_modalities": modalities, "output_modalities": ["text"], "context_length": stack.context}


def _require_generator(engine: Engine) -> None:
    _require_ready(engine)
    if isinstance(engine.stack, MayaStack):
        raise InvalidRequestError("this stack supports chat completions only", param="family")


def _render_stack(engine: Engine, model: object) -> Stack:
    """Resolve a queued job's target without loading it onto the GPU."""
    if model is None:
        _require_ready(engine)
        stack = engine.stack
    else:
        if not isinstance(model, str) or not model.strip():
            raise InvalidRequestError("model must be a stack id", param="model")
        try:
            stack = load_stack(model)
        except InvalidRequestError as exc:
            raise InvalidRequestError(exc.message, param="model") from exc
    if isinstance(stack, MayaStack):
        raise InvalidRequestError("this stack supports chat completions only", param="family")
    return stack


def _png_from_job(job: Job) -> bytes:
    if job.kind in ("video", "prop3d") or job.status != "succeeded":
        raise ServerError("job has no image", status_code=409)
    try:
        b64 = job.result["data"][0]["b64_json"]
        png = base64.b64decode(b64)
        Image.open(BytesIO(png)).load()
    except (TypeError, KeyError, IndexError, ValueError, OSError, Image.UnidentifiedImageError) as exc:
        raise ServerError("job image is not a png", status_code=500) from exc
    return png


def _jpeg_result(result: dict) -> dict:
    png = base64.b64decode(result["data"][0]["b64_json"])
    jpeg = png_to_jpeg(png)
    data0 = dict(result["data"][0])
    data0["b64_json"] = base64.b64encode(jpeg).decode("ascii")
    out = dict(result)
    out["data"] = [data0, *result["data"][1:]]
    out["output_format"] = "jpeg"
    return out


def _slim_video_result(result: dict) -> dict:
    out = dict(result)
    data = result.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        slim = dict(data[0])
        slim.pop("b64_json", None)
        out["data"] = [slim, *data[1:]]
    out.pop("poster_b64", None)
    return out


def _job_response(store: JobStore, job, *, status_code: int = 200) -> JSONResponse:
    headers = {}
    if status_code == 202:
        headers["Location"] = f"/v1/jobs/{job.id}"
    content = store.to_dict(job)
    if job.status == "succeeded" and job.result:
        if job.kind == "video":
            content["result"] = _slim_video_result(job.result)
        elif job.kind != "prop3d":
            try:
                content["result"] = _jpeg_result(job.result)
            except (TypeError, KeyError, IndexError, ValueError, OSError) as trans:
                raise ServerError("job image is not a png", status_code=500) from trans
    return JSONResponse(
        status_code=status_code,
        content=content,
        headers=headers,
    )



def _export_comment(job: Job) -> str:
    return format_export_comment(
        prompt=job.prompt,
        stack=job.stack,
        seed=job.seed,
        kind=job.kind,
    )


async def _read_optional_image(form, name: str) -> Image.Image | None:
    items = [item for item in form.getlist(name) if hasattr(item, "read")]
    if not items:
        return None
    if len(items) != 1:
        raise InvalidRequestError(f"at most one {name} is allowed", param=name)
    raw = await items[0].read()
    try:
        return Image.open(BytesIO(raw)).convert("RGB")
    except (OSError, Image.UnidentifiedImageError) as trans:
        raise InvalidRequestError(
            f"{name} must be a readable image file",
            param=name,
        ) from trans


def create_app(engine: Engine, jobs: JobStore | None = None) -> FastAPI:
    store = jobs or JobStore()
    access_logs = AccessLogBuffer()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        access_logger = logging.getLogger("uvicorn.access")
        access_logger.addHandler(access_logs)
        try:
            yield
        finally:
            access_logger.removeHandler(access_logs)
            access_logs.close()
            store.stop()
            close = getattr(engine, "close", None)
            if close is not None:
                await asyncio.to_thread(close)

    app = FastAPI(title="flux3", lifespan=lifespan)
    app.state.engine = engine
    app.state.jobs = store
    store.start_worker(engine)
    static_dir = Path(__file__).resolve().parent / "static"

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(static_dir / "index.html", media_type="text/html")

    @app.get("/favicon.ico")
    async def favicon() -> FileResponse:
        return FileResponse(static_dir / "favicon.ico", media_type="image/x-icon")

    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.exception_handler(Flux3Error)
    async def flux3_error(_, exc: Flux3Error) -> JSONResponse:
        headers = {"Retry-After": "30"} if isinstance(exc, RateLimitError) else None
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(exc),
            headers=headers,
        )

    @app.get("/health")
    async def health() -> JSONResponse:
        if not engine.is_ready():
            return JSONResponse(status_code=503, content={"status": "loading"})
        payload = {"status": "ok", "model": _stack_id(engine)}
        stack = getattr(engine, "stack", None)
        if isinstance(stack, MayaStack):
            payload.update(family=stack.family, **_maya_capabilities(stack))
        return JSONResponse(payload)

    @app.get("/v1/logs")
    async def logs() -> JSONResponse:
        return JSONResponse({"lines": access_logs.snapshot()}, headers={"Cache-Control": "no-store"})

    @app.get("/v1/captions/formats")
    async def caption_formats() -> dict:
        return {"object": "list", "data": list_caption_formats()}

    @app.get("/v1/captions/formats/{name}")
    async def caption_format_template(name: str) -> dict:
        return {"id": name, "instructions": load_caption_format(name)}

    @app.get("/v1/models")
    async def models() -> dict:
        selected = _stack_id(engine)
        resident = await asyncio.to_thread(engine.is_loaded)
        loaded = selected if resident and _stack_id(engine) == selected else None
        return {
            "object": "list",
            "data": [
                {
                    "id": stack.id,
                    "object": "model",
                    "created": 0,  # Stack creation dates are not tracked.
                    "owned_by": "flux3",
                    "loaded": stack.id == loaded,
                    "family": stack.family,
                    "form": stack_form(stack),
                    **(_maya_capabilities(stack) if isinstance(stack, MayaStack) else {}),
                }
                for stack in list_stacks()
            ],
        }

    @app.post("/v1/stacks/load")
    async def load_stack_route(payload: dict) -> JSONResponse:
        stack_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(stack_id, str) or not stack_id.strip():
            raise InvalidRequestError("id is required", param="id")
        stack_id = stack_id.strip()
        known = {stack.id for stack in list_stacks()}
        if stack_id not in known:
            try:
                load_stack(stack_id)
            except InvalidRequestError as exc:
                if exc.message == "stack not found":
                    raise ServerError("stack not found", status_code=404) from exc
                raise
        if _stack_id(engine) == stack_id and engine.is_ready():
            return JSONResponse({"id": stack_id, "status": "ok"})
        try:
            await asyncio.to_thread(store.switch_stack, stack_id)
        except InvalidRequestError as exc:
            if exc.message == "stack not found":
                raise ServerError("stack not found", status_code=404) from exc
            raise
        except Flux3Error:
            raise
        except Exception as exc:
            raise ServerError(str(exc), status_code=503) from exc
        return JSONResponse({"id": stack_id, "status": "ok"})

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        payload = await read_chat_body(request)
        explicit_model = "model" in payload
        if explicit_model:
            model = payload["model"]
            if not isinstance(model, str) or not model.strip():
                raise InvalidRequestError("model must be a known text stack", param="model")
            try:
                stack = load_stack(model)
            except InvalidRequestError as exc:
                raise InvalidRequestError(exc.message, param="model") from exc
        else:
            _require_ready(engine)
            stack = engine.stack
        if not isinstance(stack, MayaStack):
            raise InvalidRequestError("chat completions require a text-maya stack", param="model")
        payload = validate_chat(payload, stack)

        @asynccontextmanager
        async def keep_backend():
            async with store.reserve_chat_backend(
                stack.id, request.headers.get("x-flux3-ask-batch"), allow_switch=explicit_model
            ) as (active_stack, url):
                if active_stack != stack:
                    raise ServerError("active stack changed", status_code=409)
                from flux3.chat_media import prepare_audio
                await prepare_audio(payload)
                yield url

        return MayaChatResponse("", payload, context=stack.context, backend_guard=keep_backend())

    @app.post('/v1/studio/ask/next')
    async def ask_next(request: Request) -> Response:
        stack = load_stack(INKLING_BASALT_STACK)
        if not isinstance(stack, MayaStack):
            raise ServerError('Studio Ask chat stack is unavailable', status_code=503)
        class NextChatResponse(Response):
            async def __call__(self, scope, receive, send):
                async def respond():
                    try:
                        async with store.reserve_next_chat(stack.id) as token:
                            await send({
                                'type': 'http.response.start', 'status': 200,
                                'headers': [(b'content-type', b'text/plain'),
                                            (b'cache-control', b'no-store'),
                                            (b'x-accel-buffering', b'no')],
                            })
                            await send({'type': 'http.response.body',
                                        'body': (token + '\n').encode(), 'more_body': True})
                            # The browser closes this stream when its Ask queue drains.
                            await asyncio.sleep(3600)
                            await send({'type': 'http.response.body', 'body': b''})
                    except Flux3Error as exc:
                        await JSONResponse(error_body(exc), status_code=exc.status_code)(scope, receive, send)

                await relay_until_disconnect(respond(), receive)

        return NextChatResponse()

    async def completed_image(response: JSONResponse) -> JSONResponse:
        job_id = json.loads(response.body)["id"]
        job = store.get(job_id)
        assert job is not None
        try:
            async with asyncio.timeout(1800):
                while job.status in {"queued", "running"}:
                    await asyncio.sleep(0.1)
        except TimeoutError:
            raise ServerError(f"timed out waiting for job {job_id}", status_code=504)
        if job.status != "succeeded":
            return JSONResponse({"error": job.error or error_body(ServerError("job cancelled"))["error"]}, status_code=500)
        return JSONResponse({"created": job.result["created"], "data": job.result["data"]})

    def check_openai_options(values):
        supported = {"prompt", "model", "n", "size", "response_format", "user",
                     "seed", "steps", "lora", "negative_prompt", "strength",
                     "image", "image[]", "mask", "inpainting_mask_invert"}
        for key in values:
            if key not in supported:
                raise InvalidRequestError(f"{key} is not supported", param=key)

    @app.post("/v1/images/generations")
    async def openai_generations(payload: dict) -> JSONResponse:
        check_openai_options(payload)
        return await completed_image(await generations(payload))

    @app.post("/v1/images/edits")
    async def openai_edits(request: Request) -> JSONResponse:
        check_openai_options(await request.form())
        return await completed_image(await edits(request))

    @app.post("/v1/jobs/images/generations")
    async def generations(payload: dict) -> JSONResponse:
        stack = _render_stack(engine, payload.get("model"))
        limits = stack.limits
        family = stack.family
        if family in {"h3v-sdcpp", "h3v-comfy"}:
            raise InvalidRequestError(
                "image generate is not supported on this stack",
                param="family",
            )
        if payload.get("mask") is not None:
            raise InvalidRequestError("mask is not supported", param="mask")
        req = parse_image_request(
            payload,
            default_size=limits.default_size,
            model_id=stack.id,
            limits=limits,
            family=family,
        )
        job = store.enqueue(
            kind="generate",
            prompt=req.prompt,
            width=req.width,
            height=req.height,
            seed=req.seed,
            steps=req.steps,
            loras=req.loras,
            negative_prompt=req.negative_prompt,
            strength=req.strength,
            stack=stack.id,
        )
        return _job_response(store, job, status_code=202)

    @app.post("/v1/jobs/images/edits")
    async def edits(request: Request) -> JSONResponse:
        form = await request.form()
        stack = _render_stack(engine, form.get("model"))
        limits = stack.limits
        family = stack.family
        if family in {"h3v-sdcpp", "h3v-comfy"}:
            raise InvalidRequestError(
                "image edit is not supported on this stack",
                param="family",
            )
        files = [
            item
            for key in ("image", "image[]")
            for item in form.getlist(key)
            if hasattr(item, "read")
        ]
        mask_items = [item for item in form.getlist("mask") if hasattr(item, "read")]
        mask_image = None
        if mask_items:
            if not files:
                raise InvalidRequestError("mask requires an image", param="mask")
            if len(mask_items) != 1:
                raise InvalidRequestError("at most one mask is allowed", param="mask")
            raw = await mask_items[0].read()
            try:
                decoded = Image.open(BytesIO(raw))
                if "A" in decoded.getbands() or "transparency" in decoded.info:
                    mask_image = ImageOps.invert(decoded.convert("RGBA").getchannel("A")).convert("RGB")
                else:
                    mask_image = decoded.convert("RGB")
            except (OSError, Image.UnidentifiedImageError) as exc:
                raise InvalidRequestError(
                    "mask must be a readable image file",
                    param="mask",
                ) from exc
        invert = False
        if form.get("inpainting_mask_invert") is not None:
            invert = _as_bool(form.get("inpainting_mask_invert"), param="inpainting_mask_invert")
        if not files:
            raise InvalidRequestError("at least one image is required", param="image")
        if len(files) > limits.max_edit_images:
            raise InvalidRequestError(
                f"at most {limits.max_edit_images} images are allowed",
                param="image",
            )
        images: list[Image.Image] = []
        for item in files:
            raw = await item.read()
            try:
                images.append(Image.open(BytesIO(raw)).convert("RGB"))
            except (OSError, Image.UnidentifiedImageError) as exc:
                raise InvalidRequestError(
                    "image must be a readable image file",
                    param="image",
                ) from exc
        if mask_image is not None and mask_image.size != images[0].size:
            raise InvalidRequestError("mask dimensions must match the first image", param="mask")
        payload = {
            "prompt": form.get("prompt"),
            "model": form.get("model"),
            "n": form.get("n"),
            "size": form.get("size"),
            "seed": form.get("seed"),
            "steps": form.get("steps"),
            "response_format": form.get("response_format"),
            "negative_prompt": form.get("negative_prompt"),
            "strength": form.get("strength"),
        }
        lora_vals = [str(v) for v in form.getlist("lora") if v]
        if len(lora_vals) == 1 and "," in lora_vals[0]:
            payload["lora"] = [p.strip() for p in lora_vals[0].split(",") if p.strip()]
        else:
            payload["lora"] = lora_vals
        req = parse_image_request(
            payload,
            default_size=None,
            model_id=stack.id,
            limits=limits,
            family=family,
            allow_strength=True,
        )
        job = store.enqueue(
            kind="edit",
            prompt=req.prompt,
            width=req.width,
            height=req.height,
            seed=req.seed,
            steps=req.steps,
            loras=req.loras,
            images=images,
            negative_prompt=req.negative_prompt,
            strength=req.strength,
            mask=mask_image,
            inpainting_mask_invert=invert,
            stack=stack.id,
        )
        return _job_response(store, job, status_code=202)

    @app.post("/v1/videos/generations")
    async def video_generations(request: Request) -> JSONResponse:
        first_frame = None
        last_frame = None
        ref_images: list[Image.Image] = []
        content_type = (request.headers.get("content-type") or "").lower()
        if "multipart/form-data" in content_type:
            form = await request.form()
            payload = {
                "prompt": form.get("prompt"),
                "model": form.get("model"),
                "size": form.get("size"),
                "seed": form.get("seed"),
                "steps": form.get("steps"),
                "video_frames": form.get("video_frames"),
                "refiner": form.get("refiner"),
                "refiner_steps": form.get("refiner_steps"),
                "mode": form.get("mode"),
                "lora": form.getlist("lora"),
            }
            first_frame = await _read_optional_image(form, "first_frame")
            last_frame = await _read_optional_image(form, "last_frame")
            if last_frame is not None and first_frame is None:
                raise InvalidRequestError(
                    "last_frame requires first_frame",
                    param="last_frame",
                )
            for item in form.getlist("ref_image"):
                if not hasattr(item, "read"):
                    continue
                raw = await item.read()
                try:
                    ref_images.append(Image.open(BytesIO(raw)).convert("RGB"))
                except (OSError, Image.UnidentifiedImageError) as trans:
                    raise InvalidRequestError(
                        "ref_image must be a readable image file",
                        param="ref_image",
                    ) from trans
            if len(ref_images) > 9:
                raise InvalidRequestError("at most 9 ref_image files are allowed", param="ref_image")
        else:
            raw = await request.body()
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as trans:
                raise InvalidRequestError("json body is required", param="body") from trans
            if not isinstance(payload, dict):
                raise InvalidRequestError("json body is required", param="body")
        stack = _render_stack(engine, payload.get("model"))
        family = stack.family
        if family != "h3v-comfy" and (first_frame is not None or last_frame is not None):
            param = "first_frame" if first_frame is not None else "last_frame"
            raise InvalidRequestError(f"{param} is not supported", param=param)
        refiner_steps = payload.get('refiner_steps')
        if isinstance(refiner_steps, str) and request.headers.get('content-type', '').startswith('multipart/form-data'):
            try:
                refiner_steps = int(refiner_steps)
            except ValueError:
                raise InvalidRequestError('refiner_steps must be an integer from 1 to 12', param='refiner_steps')
        if refiner_steps is not None and (family != 'h3v-comfy' or type(refiner_steps) is not int or not 1 <= refiner_steps <= 12):
            raise InvalidRequestError('refiner_steps must be an integer from 1 to 12 on 10Eros', param='refiner_steps')
        refiner = payload.get('refiner')
        if refiner is not None and (family != 'h3v-comfy' or refiner not in ('mmh3', 'synctile')):
            raise InvalidRequestError('refiner must be mmh3 or synctile on 10Eros', param='refiner')
        req = parse_video_request(
            payload,
            limits=stack.limits,
            family=family,
            model_id=stack.id,
        )
        if req.mode == "reference":
            if first_frame is not None or last_frame is not None:
                raise InvalidRequestError("first_frame is not used in reference mode", param="first_frame")
            if not ref_images:
                raise InvalidRequestError("at least one ref_image is required", param="ref_image")
        elif ref_images:
            raise InvalidRequestError("ref_image requires mode=reference", param="ref_image")
        job = store.enqueue(
            kind="video",
            prompt=req.prompt,
            width=req.width,
            height=req.height,
            seed=req.seed,
            steps=req.steps,
            loras=req.loras,
            frames=req.frames,
            first_frame=first_frame,
            last_frame=last_frame,
            mode=req.mode,
            ref_images=ref_images or None,
            refiner=(refiner or stack.comfy.refiner) if family == "h3v-comfy" else None,
            refiner_steps=(stack.comfy.refiner_steps if refiner_steps is None else refiner_steps)
            if family == "h3v-comfy" else None,
            stack=stack.id,
        )
        return _job_response(store, job, status_code=202)

    @app.post("/v1/images/captions")
    async def captions(request: Request) -> JSONResponse:
        _require_generator(engine)
        caption_stack = engine.stack
        if caption_stack.family == "h3v-comfy":
            raise InvalidRequestError(
                "caption is not supported on this stack",
                param="family",
            )
        form = await request.form()
        if form.get("mask") is not None:
            raise InvalidRequestError("mask is not supported", param="mask")
        files = [
            item
            for key in ("image", "image[]")
            for item in form.getlist(key)
            if hasattr(item, "read")
        ]
        if not files:
            raise InvalidRequestError("at least one image is required", param="image")
        if len(files) > MAX_EDIT_IMAGES:
            raise InvalidRequestError(
                f"at most {MAX_EDIT_IMAGES} images are allowed",
                param="image",
            )
        images: list[Image.Image] = []
        for item in files:
            raw = await item.read()
            try:
                images.append(Image.open(BytesIO(raw)).convert("RGB"))
            except (OSError, Image.UnidentifiedImageError) as exc:
                raise InvalidRequestError(
                    "image must be a readable image file",
                    param="image",
                ) from exc
        prompt = form.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            prompt = ""
        raw_format = form.get("format")
        if raw_format is None or (isinstance(raw_format, str) and not raw_format.strip()):
            fmt = None
        elif not isinstance(raw_format, str):
            raise InvalidRequestError("format must be a string", param="format")
        else:
            fmt = raw_format.strip()
        load_caption_format(fmt, default=caption_stack.pup.caption_format)  # 400 if unknown

        def render_caption():
            with store.reserve_engine():
                _require_generator(engine)
                if engine.stack is not caption_stack:
                    raise ServerError("active stack changed", status_code=409)
                return engine.caption(prompt, images, format=fmt), _stack_id(engine)

        text, model = await asyncio.to_thread(render_caption)
        return JSONResponse({"text": text, "model": model})

    @app.get("/v1/jobs")
    async def list_jobs() -> dict:
        return {
            "object": "list",
            "data": [store.to_list_item(job) for job in store.list_jobs()],
        }

    @app.post('/v1/jobs/{job_id}/extend/references')
    async def extension_references(job_id: str, request: Request):
        parent_job = store.get(job_id)
        record = store.to_dict(parent_job) if parent_job else read_record(job_id)
        if record is None:
            raise ServerError('job not found', status_code=404)
        result = record.get('result') or {}
        if record.get('status') != 'succeeded' or record.get('stack') != '10eros-max-turbo-beta7' or not result.get('source_id'):
            raise ServerError('expected a completed 10Eros clip', status_code=409)
        body, uploads = await parse_extension(request)

        def preview():
            import tempfile
            from flux3.longtake import Segments
            from flux3.longtake_refs import select_stills
            sources = SourceStore()
            segments = Segments()
            parent = segments.from_source(result['source_id'])
            manifest = sources.load(result['source_id'])
            with tempfile.TemporaryDirectory() as directory:
                paths = []
                for index, raw in enumerate(uploads):
                    path = Path(directory) / f'{index}.png'
                    path.write_bytes(raw)
                    paths.append(path)
                selected = select_stills(segments, sources, parent, manifest, paths,
                                         body.preserve_parent_stills, body.ancestor_depth, excluded=body.excluded_references)
            data = []
            for index, (raw, origin) in enumerate(selected, 1):
                with Image.open(BytesIO(raw)) as image:
                    image.thumbnail((256, 256))
                    buffer = BytesIO()
                    image.convert('RGB').save(buffer, format='JPEG', quality=85)
                data.append({'number': index, 'origin': origin,
                             'thumbnail': 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()})
            return {'data': data}
        try:
            return await asyncio.to_thread(preview)
        except (OSError, ValueError, KeyError) as exc:
            raise ServerError(f'reference preview unavailable: {exc}', status_code=409) from exc

    @app.post('/v1/jobs/{job_id}/extend', status_code=202)
    async def extend_job(job_id: str, request: Request):
        parent = store.get(job_id)
        record = store.to_dict(parent) if parent else read_record(job_id)
        if record is None:
            raise ServerError('job not found', status_code=404)
        result = record.get('result') or {}
        stack = '10eros-max-turbo-beta7'
        if (record['status'] != 'succeeded' or record['kind'] != 'video' or record['stack'] != stack
                or not result.get('source_id') or not result.get('checkpoint_id')):
            raise ServerError('parent must be a completed 10Eros video with source and checkpoint', status_code=409)
        target = _render_stack(engine, stack)
        body, stills = await parse_extension(request)
        if result['frame_count'] < body.overlap_frames:
            raise InvalidRequestError('parent shorter than overlap', param='overlap_frames')
        options = body.model_dump(exclude={'prompt','video_frames','seed','include_parent_prompt'})
        if options['refiner_steps'] is None:
            options['refiner_steps'] = target.comfy.refiner_steps
        # Keep the selected clip's prompt, not the prompt of its earliest ancestor.
        # Use its saved input text rather than graph text with auto-added picture tags.
        try:
            manifest = await asyncio.to_thread(SourceStore().load, result['source_id'])
            meta = manifest['metadata']
            parent_prompt = meta.get('longtake', {}).get('extension_prompt') or meta['prompt']
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise ServerError('parent source prompt unavailable', status_code=409) from exc
        effective_prompt = (
            f"Previous shot (already happened): {parent_prompt.strip()}\n\n"
            f"Continue from its final moment, without a cut. What happens next: {body.prompt.strip()}"
            if body.include_parent_prompt else
            f"Continue directly from the supplied video tail, without a cut or restarting the action. "
            f"What happens next: {body.prompt.strip()}"
        )
        job = store.enqueue(kind='video', prompt=effective_prompt, frames=body.video_frames, seed=body.seed,
                            steps=0,width=None,height=None,stack=stack,parent_job_id=job_id,
                            extension=dict(parent_source_id=result['source_id'],still_bytes=stills,
                                           extension_prompt=body.prompt, **options))
        return _job_response(store,job,status_code=202)

    @app.post("/v1/jobs/props")
    async def create_prop(request: Request) -> JSONResponse:
        async with request.form(max_files=1, max_fields=2) as form:
            file = form.get("image")
            if not hasattr(file, "read"):
                raise InvalidRequestError("one reference image is required", param="image")
            prompt = form.get("prompt", "")
            if not isinstance(prompt, str) or len(prompt) > 2000:
                raise InvalidRequestError("prompt must be at most 2000 characters", param="prompt")
            raw = await file.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise InvalidRequestError("image exceeds 8 MiB", param="image")
            try:
                with Image.open(BytesIO(raw)) as decoded:
                    if decoded.width * decoded.height > 16_000_000:
                        raise ValueError("image exceeds 16 megapixels")
                    image = ImageOps.exif_transpose(decoded).convert("RGB")
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                raise InvalidRequestError("expected a readable image of at most 16 megapixels", param="image") from exc
        prop3d.forge_root()
        stack = _render_stack(engine, prop3d.EDIT)
        job = store.enqueue(kind="prop3d", prompt=prompt.strip(), width=None, height=None,
                            seed=None, steps=stack.limits.default_steps, images=[image], stack=prop3d.STACK)
        return _job_response(store, job, status_code=202)

    @app.post("/v1/jobs/{job_id}/prop/resume")
    async def resume_prop(job_id: str) -> JSONResponse:
        if not prop3d.valid_job_id(job_id):
            raise ServerError("prop checkpoint not found", status_code=404)
        previous = store.get(job_id)
        if previous and previous.status in ("queued", "running"):
            raise ServerError("prop job is still active", status_code=409)
        image, options = await asyncio.to_thread(prop3d.read_checkpoint, job_id)
        prop3d.forge_root()
        job = store.enqueue(kind="prop3d", width=None, height=None, images=[image],
                            stack=prop3d.STACK, prop_resume_from=job_id, **options)
        return _job_response(store, job, status_code=202)

    @app.get("/v1/jobs/{job_id}/prop/{name}")
    async def prop_artifact(job_id: str, name: str) -> Response:
        if not prop3d.valid_job_id(job_id) or name not in prop3d.ARTIFACTS:
            raise ServerError("prop artifact not found", status_code=404)
        path = prop3d.artifact_root() / job_id / name
        if not path.is_file():
            raise ServerError("prop artifact not found", status_code=404)
        return FileResponse(path, filename=name, media_type="application/octet-stream",
                            headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/v1/jobs/{job_id}")
    async def get_job(job_id: str) -> JSONResponse:
        job = store.get(job_id)
        if job is None:
            record = read_record(job_id)
            if not record:
                raise ServerError("job not found", status_code=404)
        else:
            record = json.loads(_job_response(store, job).body)
        source_id = (record.get('result') or {}).get('source_id')
        if record.get('parent_job_id') and source_id:
            try:
                manifest = await asyncio.to_thread(SourceStore().load, source_id)
                instruction = manifest['metadata'].get('longtake', {}).get('extension_prompt')
                if isinstance(instruction, str):
                    record['continuation_prompt'] = instruction
            except (OSError, ValueError, KeyError):
                pass
        return JSONResponse(record)

    @app.get("/v1/checkpoints/{checkpoint_id}")
    async def get_checkpoint(checkpoint_id: str) -> JSONResponse:
        try:
            record = load_checkpoint(checkpoint_id)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise ServerError("checkpoint not found", status_code=404) from exc
        return JSONResponse({"checkpoint_id": checkpoint_id, "metadata": record["metadata"]})
    @app.get("/v1/jobs/{job_id}/jpeg")
    async def get_job_jpeg(job_id: str) -> Response:
        job = store.get(job_id)
        if job is None or (job.kind == 'video' and job.status == 'succeeded' and not (job.result or {}).get('poster_b64')):
            record = read_record(job_id)
            if record:
                result = record['result']
                frame_index = result.get('overlap_frames', 0) if record.get('parent_job_id') else 0
                jpeg = await asyncio.to_thread(source_poster, result['source_id'], frame_index)
                return Response(content=jpeg, media_type='image/jpeg')
        if job is None:
            raise ServerError("job not found", status_code=404)
        if job.kind == "video":
            if job.status != "succeeded" or not job.result:
                raise ServerError("job has no image", status_code=409)
            try:
                jpeg = base64.b64decode(job.result["poster_b64"])
            except (TypeError, KeyError, ValueError) as exc:
                raise ServerError("job has no poster", status_code=500) from exc
            stem = filename_stem(job.id, job.created)
            jpeg = stamp_jpeg_comment(jpeg, _export_comment(job))
            return Response(
                content=jpeg,
                media_type="image/jpeg",
                headers={"Content-Disposition": f'inline; filename="{stem}.jpg"'},
            )
        png = _png_from_job(job)
        try:
            jpeg = png_to_jpeg(png)
        except ValueError as exc:
            raise ServerError("job image is not a png", status_code=500) from exc
        stem = filename_stem(job.id, job.created)
        jpeg = stamp_jpeg_comment(jpeg, _export_comment(job))
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Content-Disposition": f'inline; filename="{stem}.jpg"'},
        )

    @app.get("/v1/jobs/{job_id}/png")
    async def get_job_png(job_id: str) -> Response:
        job = store.get(job_id)
        if job is None:
            raise ServerError("job not found", status_code=404)
        png = _png_from_job(job)
        stem = filename_stem(job.id, job.created)
        png = stamp_png_comment(png, _export_comment(job))
        return Response(
            content=png,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{stem}.png"'},
        )

    @app.get('/v1/jobs/{job_id}/chain')
    async def get_job_chain(job_id: str) -> Response:
        import tempfile
        from starlette.background import BackgroundTask
        from flux3.chain import chain_pieces, stitch

        pieces = await asyncio.to_thread(chain_pieces, job_id)
        name = f'{job_id}-chain.mp4'
        if len(pieces) == 1:
            return FileResponse(pieces[0].path, media_type='video/mp4', filename=name)
        tmp = tempfile.TemporaryDirectory(prefix='flux3-chain-')
        dest = Path(tmp.name) / name
        try:
            await asyncio.to_thread(stitch, pieces, dest)
        except BaseException:
            tmp.cleanup()
            raise
        return FileResponse(dest, media_type='video/mp4', filename=name,
                            background=BackgroundTask(tmp.cleanup))

    @app.get('/v1/jobs/{job_id}/ancestors')
    async def get_video_ancestors(job_id: str):
        def collect():
            rows = []
            seen = set()
            current = job_id
            while current:
                if current in seen:
                    raise ServerError('invalid job ancestry', status_code=409)
                seen.add(current)
                job = store.get(current)
                record = store.to_dict(job) if job else read_record(current)
                if record is None:
                    if not rows:
                        raise ServerError('job not found', status_code=404)
                    return {'data': rows, 'missing_parent': current}
                if record.get('kind') != 'video' or record.get('status') != 'succeeded':
                    raise ServerError('expected completed video ancestry', status_code=409)
                rows.append({'id': current, 'parent_job_id': record.get('parent_job_id'),
                             'frame_count': (record.get('result') or {}).get('frame_count')})
                current = record.get('parent_job_id')
            return {'data': rows, 'missing_parent': None}
        return await asyncio.to_thread(collect)

    @app.get('/v1/jobs/{job_id}/frame/{position}')
    async def get_video_frame(job_id: str, position: int) -> Response:
        if position not in (0, 1, 2, 3):
            raise ServerError('frame position must be 0, 1, 2 or 3', status_code=400)
        job = store.get(job_id)
        record = store.to_dict(job) if job else read_record(job_id)
        if record is None:
            raise ServerError('job not found', status_code=404)
        result = record.get('result') or {}
        if record.get('kind') != 'video' or record.get('status') != 'succeeded':
            raise ServerError('job has no completed video', status_code=409)
        frames = result.get('frame_count')
        if not isinstance(frames, int) or frames < 1:
            raise ServerError('video frame count unavailable', status_code=409)
        frame_index = round((frames - 1) * position / 3)
        if result.get('source_id'):
            jpeg = await asyncio.to_thread(source_poster, result['source_id'], frame_index)
        else:
            from flux3.video import mp4_first_frame_jpeg
            try:
                video = base64.b64decode(result['data'][0]['b64_json'])
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ServerError('video unavailable', status_code=404) from exc
            jpeg = await asyncio.to_thread(mp4_first_frame_jpeg, video, frame_index=frame_index)
        return Response(jpeg, media_type='image/jpeg')

    @app.get("/v1/jobs/{job_id}/video")
    async def get_job_video(job_id: str) -> Response:
        job = store.get(job_id)
        if job is None or (job.parent_job_id and job.status == 'succeeded'):
            record = read_record(job_id)
            if record:
                sources = SourceStore(); sid = record['result']['source_id']
                try:
                    m = await asyncio.to_thread(sources.load,sid)
                except (FileNotFoundError,ValueError) as exc:
                    raise ServerError('video source unavailable',status_code=404) from exc
                filename = ('postflight.mp4' if record['result'].get('postflight') == 'black_overlap'
                            else m['output']['stored_name'])
                return FileResponse(sources.root/sid/filename,media_type='video/mp4')
            raise ServerError("job not found", status_code=404)
        if job.kind != "video" or job.status != "succeeded":
            raise ServerError("job has no video", status_code=409)
        try:
            b64 = job.result["data"][0]["b64_json"]
            webm = base64.b64decode(b64)
        except (TypeError, KeyError, IndexError, ValueError) as exc:
            raise ServerError("job video is not an mp4", status_code=500) from exc
        stem = filename_stem(job.id, job.created)
        webm = stamp_mp4_comment(webm, _export_comment(job))
        return Response(
            content=webm,
            media_type="video/mp4",
            headers={"Content-Disposition": f'attachment; filename="{stem}.mp4"'},
        )

    @app.delete("/v1/jobs/{job_id}")
    async def delete_job(job_id: str) -> JSONResponse:
        job = store.cancel(job_id)
        return _job_response(store, job)

    return app
