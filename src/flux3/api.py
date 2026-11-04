from __future__ import annotations

import asyncio
import base64
import time

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from flux3.constants import MODEL_ID
from flux3.engine import Engine
from flux3.errors import Flux3Error, ServerError, error_body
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
        )
        return _image_payload(result)

    return app
