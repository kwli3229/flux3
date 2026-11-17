from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from flux3.captions import load_caption_format
from flux3.constants import MAX_EDIT_IMAGES, MODEL_ID
from flux3.engine import Engine
from flux3.errors import Flux3Error, InvalidRequestError, RateLimitError, ServerError, error_body
from flux3.filenames import filename_stem
from flux3.jpeg import png_to_jpeg
from flux3.jobs import Job, JobStore
from flux3.schemas import _as_bool, parse_image_request, parse_video_request
from flux3.stack import list_stacks, load_stack, stack_form


def _stack_id(engine: Engine) -> str:
    return getattr(engine, "stack_id", MODEL_ID)


def _require_ready(engine: Engine) -> None:
    if not engine.is_ready():
        raise ServerError("model is still loading", status_code=503)


def _png_from_job(job: Job) -> bytes:
    if job.kind == "video" or job.status != "succeeded":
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


def _job_response(store: JobStore, job, *, status_code: int = 200) -> JSONResponse:
    headers = {}
    if status_code == 202:
        headers["Location"] = f"/v1/jobs/{job.id}"
    content = store.to_dict(job)
    if job.kind != "video" and job.status == "succeeded" and job.result:
        try:
            content["result"] = _jpeg_result(job.result)
        except (TypeError, KeyError, IndexError, ValueError, OSError) as exc:
            raise ServerError("job image is not a png", status_code=500) from exc
    return JSONResponse(
        status_code=status_code,
        content=content,
        headers=headers,
    )


def create_app(engine: Engine, jobs: JobStore | None = None) -> FastAPI:
    store = jobs or JobStore()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        store.stop()

    app = FastAPI(title="flux3", lifespan=lifespan)
    app.state.engine = engine
    app.state.jobs = store
    store.start_worker(engine)
    static_dir = Path(__file__).resolve().parent / "static"

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(static_dir / "index.html", media_type="text/html")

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
        return JSONResponse({"status": "ok", "model": _stack_id(engine)})

    @app.get("/v1/models")
    async def models() -> dict:
        loaded = _stack_id(engine)
        return {
            "object": "list",
            "data": [
                {
                    "id": stack.id,
                    "object": "model",
                    "owned_by": "flux3",
                    "loaded": stack.id == loaded,
                    "family": stack.family,
                    "form": stack_form(stack),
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
            await asyncio.to_thread(engine.switch, stack_id)
        except InvalidRequestError as exc:
            if exc.message == "stack not found":
                raise ServerError("stack not found", status_code=404) from exc
            raise
        except Flux3Error:
            raise
        except Exception as exc:
            raise ServerError(str(exc), status_code=503) from exc
        return JSONResponse({"id": stack_id, "status": "ok"})

    @app.post("/v1/images/generations")
    async def generations(payload: dict) -> JSONResponse:
        _require_ready(engine)
        limits = engine.stack.limits
        family = engine.stack.family
        if family in {"h3v", "comfy"}:
            raise InvalidRequestError(
                "image generate is not supported on this stack",
                param="family",
            )
        if payload.get("mask") is not None:
            raise InvalidRequestError("mask is not supported", param="mask")
        req = parse_image_request(
            payload,
            default_size=limits.default_size,
            model_id=_stack_id(engine),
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
        )
        return _job_response(store, job, status_code=202)

    @app.post("/v1/images/edits")
    async def edits(request: Request) -> JSONResponse:
        _require_ready(engine)
        limits = engine.stack.limits
        family = engine.stack.family
        if family in {"h3v", "comfy"}:
            raise InvalidRequestError(
                "image edit is not supported on this stack",
                param="family",
            )
        form = await request.form()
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
                mask_image = Image.open(BytesIO(raw)).convert("RGB")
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
            model_id=_stack_id(engine),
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
        )
        return _job_response(store, job, status_code=202)

    @app.post("/v1/videos/generations")
    async def video_generations(payload: dict) -> JSONResponse:
        _require_ready(engine)
        req = parse_video_request(
            payload,
            limits=engine.stack.limits,
            family=engine.stack.family,
            model_id=_stack_id(engine),
        )
        job = store.enqueue(
            kind="video",
            prompt=req.prompt,
            width=req.width,
            height=req.height,
            seed=req.seed,
            steps=req.steps,
            loras=(),
            frames=req.frames,
        )
        return _job_response(store, job, status_code=202)

    @app.post("/v1/images/captions")
    async def captions(request: Request) -> JSONResponse:
        _require_ready(engine)
        if engine.stack.family == "comfy":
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
            fmt = "default"
        elif not isinstance(raw_format, str):
            raise InvalidRequestError("format must be a string", param="format")
        else:
            fmt = raw_format.strip()
        load_caption_format(fmt)  # 400 if unknown
        text = await asyncio.to_thread(engine.caption, prompt, images, format=fmt)
        return JSONResponse({"text": text, "model": _stack_id(engine)})

    @app.get("/v1/jobs")
    async def list_jobs() -> dict:
        return {
            "object": "list",
            "data": [store.to_list_item(job) for job in store.list_jobs()],
        }

    @app.get("/v1/jobs/{job_id}")
    async def get_job(job_id: str) -> JSONResponse:
        job = store.get(job_id)
        if job is None:
            raise ServerError("job not found", status_code=404)
        return _job_response(store, job)

    @app.get("/v1/jobs/{job_id}/jpeg")
    async def get_job_jpeg(job_id: str) -> Response:
        job = store.get(job_id)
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
        return Response(
            content=png,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{stem}.png"'},
        )

    @app.get("/v1/jobs/{job_id}/video")
    async def get_job_video(job_id: str) -> Response:
        job = store.get(job_id)
        if job is None:
            raise ServerError("job not found", status_code=404)
        if job.kind != "video" or job.status != "succeeded":
            raise ServerError("job has no video", status_code=409)
        try:
            b64 = job.result["data"][0]["b64_json"]
            webm = base64.b64decode(b64)
        except (TypeError, KeyError, IndexError, ValueError) as exc:
            raise ServerError("job video is not an mp4", status_code=500) from exc
        stem = filename_stem(job.id, job.created)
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
