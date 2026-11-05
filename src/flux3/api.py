from __future__ import annotations

import asyncio
import base64
import time
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from flux3.constants import MAX_EDIT_IMAGES, MODEL_ID
from flux3.engine import Engine
from flux3.errors import Flux3Error, InvalidRequestError, ServerError, error_body
from flux3.schemas import parse_image_request


def _image_payload(result) -> dict:
    return {
        "created": int(time.time()),
        "data": [
            {
                "b64_json": base64.b64encode(result.png).decode("ascii"),
                "revised_prompt": result.revised_prompt,
            }
        ],
        "size": f"{result.width}x{result.height}",
        "output_format": "png",
    }


def _require_ready(engine: Engine) -> None:
    if not engine.is_ready():
        raise ServerError("model is still loading", status_code=503)


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="flux3")
    app.state.engine = engine
    static_dir = Path(__file__).resolve().parent / "static"

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(static_dir / "index.html", media_type="text/html")

    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.exception_handler(Flux3Error)
    async def flux3_error(_, exc: Flux3Error) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=error_body(exc))

    @app.get("/health")
    async def health() -> JSONResponse:
        if not engine.is_ready():
            return JSONResponse(status_code=503, content={"status": "loading"})
        return JSONResponse({"status": "ok", "model": MODEL_ID})

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": MODEL_ID,
                    "object": "model",
                    "owned_by": "black-forest-labs",
                }
            ],
        }

    @app.post("/v1/images/generations")
    async def generations(payload: dict) -> dict:
        _require_ready(engine)
        req = parse_image_request(payload, default_size="1024x1024")
        assert req.width is not None
        assert req.height is not None
        result = await asyncio.to_thread(
            engine.generate,
            req.prompt,
            width=req.width,
            height=req.height,
            seed=req.seed,
            steps=req.steps,
            loras=req.loras,
        )
        return _image_payload(result)

    @app.post("/v1/images/edits")
    async def edits(request: Request) -> dict:
        _require_ready(engine)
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
        payload = {
            "prompt": form.get("prompt"),
            "model": form.get("model"),
            "n": form.get("n"),
            "size": form.get("size"),
            "seed": form.get("seed"),
            "steps": form.get("steps"),
            "response_format": form.get("response_format"),
        }
        lora_vals = [str(v) for v in form.getlist("lora") if v]
        if len(lora_vals) == 1 and "," in lora_vals[0]:
            payload["lora"] = [p.strip() for p in lora_vals[0].split(",") if p.strip()]
        else:
            payload["lora"] = lora_vals
        req = parse_image_request(payload, default_size=None)
        result = await asyncio.to_thread(
            engine.edit,
            req.prompt,
            images,
            width=req.width,
            height=req.height,
            seed=req.seed,
            steps=req.steps,
            loras=req.loras,
        )
        return _image_payload(result)

    return app
