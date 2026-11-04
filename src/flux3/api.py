from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from flux3.constants import MODEL_ID
from flux3.engine import Engine
from flux3.errors import Flux3Error, error_body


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

    return app
