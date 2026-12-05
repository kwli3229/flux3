from __future__ import annotations

import base64
import os
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import httpx
import typer
from PIL import Image

from flux3.constants import (
    DEFAULT_PORT,
    DEFAULT_SIZE,
    DEFAULT_STEPS,
    HEALTH_POLL_SEC,
    HEALTH_WAIT_SEC,
    JOB_POLL_INTERVAL_S,
    JOB_WAIT_SECONDS,
    MAX_EDIT_IMAGES,
    MAX_STEPS,
    MIN_STEPS,
)
from flux3.engine import Engine, EngineResult
from flux3.errors import Flux3Error, InvalidRequestError, ServerError
from flux3.schemas import parse_image_request
from flux3.stack import StackLimits
from flux3.tailscale import tailscale_ipv4

_CLI_LIMITS = StackLimits(
    min_steps=MIN_STEPS,
    max_steps=MAX_STEPS,
    default_steps=DEFAULT_STEPS,
    default_size=DEFAULT_SIZE,
    max_edit_images=MAX_EDIT_IMAGES,
)


def _port() -> int:
    return int(os.environ.get("FLUX3_PORT", DEFAULT_PORT))


def default_base_url() -> str:
    if os.environ.get("FLUX3_BASE_URL"):
        return os.environ["FLUX3_BASE_URL"].rstrip("/")
    return f"http://{tailscale_ipv4()}:{_port()}"


def default_engine() -> Engine:
    from flux3.engine import GGUFEngine

    engine = GGUFEngine()
    engine.load()
    return engine


def _write_png(path: Path, png: bytes) -> None:
    path.write_bytes(png)
    typer.echo(str(path))


def _verbose(result: EngineResult, seed: int | None) -> None:
    typer.echo(f"seed={seed}", err=True)
    typer.echo(f"size={result.width}x{result.height}", err=True)
    typer.echo(result.revised_prompt, err=True)


def _exit_for(exc: Flux3Error) -> None:
    typer.echo(exc.message, err=True)
    raise typer.Exit(2 if isinstance(exc, InvalidRequestError) else 1)


def _health(client: httpx.Client, base: str) -> int | None:
    try:
        response = client.get(f"{base}/health", timeout=5.0)
    except httpx.ConnectError:
        return None
    except httpx.HTTPError as exc:
        raise ServerError(f"health check failed: {exc}", status_code=503) from exc
    return response.status_code


def wait_for_server(
    client: httpx.Client,
    base: str,
    *,
    wait_s: float = HEALTH_WAIT_SEC,
    poll_s: float = HEALTH_POLL_SEC,
) -> bool:
    """Return True if server became ready. False if nothing is listening."""
    deadline = time.monotonic() + wait_s
    saw_loading = False
    while time.monotonic() <= deadline:
        status = _health(client, base)
        if status is None:
            if saw_loading:
                time.sleep(poll_s)
                continue
            return False
        if status == 200:
            return True
        if status == 503:
            saw_loading = True
            time.sleep(poll_s)
            continue
        time.sleep(poll_s)
    raise ServerError("timed out waiting for the model to load", status_code=503)


def _job_status_line(job: dict) -> str:
    jid = job["id"]
    status = job["status"]
    if status == "queued":
        n = job.get("queue_position") if job.get("queue_position") is not None else 0
        return f"{jid} queued ({n} ahead)"
    return f"{jid} {status}"


def _error_from_job_error(error: dict) -> Flux3Error:
    message = error.get("message") or "job failed"
    if error.get("type") == "invalid_request_error":
        return InvalidRequestError(message, param=error.get("param"))
    return ServerError(message, status_code=500)


def _engine_result_from_image_payload(payload: dict) -> EngineResult:
    png = base64.b64decode(payload["data"][0]["b64_json"])
    size = payload.get("size", "0x0")
    width, height = (int(part) for part in size.split("x"))
    return EngineResult(
        png=png,
        revised_prompt=payload["data"][0].get("revised_prompt", ""),
        width=width,
        height=height,
    )


def _result_from_http(response: httpx.Response) -> EngineResult:
    if response.status_code >= 400:
        body = response.json()
        err = body.get("error", {})
        message = err.get("message", response.text)
        param = err.get("param")
        if response.status_code == 400:
            raise InvalidRequestError(message, param=param)
        raise ServerError(message, status_code=response.status_code)
    payload = response.json()
    return _engine_result_from_image_payload(payload)


def _wait_for_job(
    client: httpx.Client,
    base: str,
    response: httpx.Response,
    *,
    wait_s: float = JOB_WAIT_SECONDS,
    poll_s: float = JOB_POLL_INTERVAL_S,
) -> EngineResult:
    if response.status_code != 202:
        return _result_from_http(response)
    job = response.json()
    last = None
    deadline = time.monotonic() + wait_s
    while time.monotonic() <= deadline:
        line = _job_status_line(job)
        if line != last:
            typer.echo(line, err=True)
            last = line
        status = job.get("status")
        if status == "succeeded":
            if not job.get("result"):
                raise ServerError("job succeeded without result", status_code=500)
            png_res = client.get(f"{base}/v1/jobs/{job['id']}/png", timeout=30.0)
            if png_res.status_code >= 400:
                return _result_from_http(png_res)
            payload = job["result"]
            size = payload.get("size", "0x0")
            width, height = (int(part) for part in size.split("x"))
            return EngineResult(
                png=png_res.content,
                revised_prompt=payload["data"][0].get("revised_prompt", ""),
                width=width,
                height=height,
            )
        if status == "failed":
            raise _error_from_job_error(job.get("error") or {})
        if status == "cancelled":
            raise ServerError("job was cancelled", status_code=500)
        time.sleep(poll_s)
        poll = client.get(f"{base}/v1/jobs/{job['id']}", timeout=30.0)
        if poll.status_code == 404:
            raise ServerError("job not found", status_code=404)
        if poll.status_code >= 400:
            return _result_from_http(poll)
        job = poll.json()
    raise ServerError("timed out waiting for job", status_code=504)


def build_app(
    *,
    engine_factory: Callable[[], Engine] = default_engine,
    http_client_factory: Callable[[], httpx.Client | None] | None = None,
    base_url_factory: Callable[[], str] = default_base_url,
    wait_s: float = HEALTH_WAIT_SEC,
    poll_s: float = HEALTH_POLL_SEC,
) -> typer.Typer:
    from flux3.loop_cli import app as loop_app

    cli = typer.Typer(no_args_is_help=True, add_completion=False)
    cli.add_typer(loop_app, name="loop")

    def resolve(*, require_ready: bool = True) -> tuple[httpx.Client | None, str | None, Engine | None]:
        # None factory → production httpx.Client (refuse → ServerError).
        # Non-None factory returning None → tests use engine_factory(); otherwise use the client.
        if http_client_factory is not None:
            client = http_client_factory()
            if client is None:
                return None, None, engine_factory()
        else:
            client = httpx.Client()
        base = base_url_factory()
        if not require_ready:
            if _health(client, base) is None:
                raise ServerError("start flux3 serve", status_code=503)
            return client, base, None
        if wait_for_server(client, base, wait_s=wait_s, poll_s=poll_s):
            return client, base, None
        raise ServerError("start flux3 serve", status_code=503)

    @cli.command()
    def generate(
        prompt: str = typer.Argument(...),
        output: Path = typer.Option(Path("out.png"), "--output", "-o"),
        size: str = typer.Option(DEFAULT_SIZE, "--size"),
        seed: int | None = typer.Option(None, "--seed"),
        steps: int | None = typer.Option(None, "--steps"),
        lora: list[str] = typer.Option([], "--lora"),
        verbose: bool = typer.Option(False, "--verbose"),
    ) -> None:
        try:
            body = {"prompt": prompt, "size": size, "response_format": "b64_json"}
            if seed is not None:
                body["seed"] = seed
            if steps is not None:
                body["steps"] = steps
            if lora:
                body["lora"] = lora
            req = parse_image_request(
                body,
                default_size=DEFAULT_SIZE,
                limits=_CLI_LIMITS,
                family="klein",
            )
            client, base, engine = resolve()
            if client is not None and base is not None:
                result = _wait_for_job(
                    client,
                    base,
                    client.post(f"{base}/v1/jobs/images/generations", json=body, timeout=30.0),
                )
            else:
                assert engine is not None
                result = engine.generate(
                    req.prompt,
                    width=req.width or 1024,
                    height=req.height or 1024,
                    seed=req.seed,
                    steps=req.steps,
                    loras=req.loras,
                )
            _write_png(output, result.png)
            if verbose:
                _verbose(result, req.seed)
        except Flux3Error as exc:
            _exit_for(exc)

    @cli.command()
    def edit(
        prompt: str = typer.Argument(...),
        image: list[Path] = typer.Option([], "--image"),
        output: Path = typer.Option(Path("out.png"), "--output", "-o"),
        size: str | None = typer.Option(None, "--size"),
        seed: int | None = typer.Option(None, "--seed"),
        steps: int | None = typer.Option(None, "--steps"),
        lora: list[str] = typer.Option([], "--lora"),
        verbose: bool = typer.Option(False, "--verbose"),
    ) -> None:
        try:
            if not image:
                raise InvalidRequestError("at least one --image is required", param="image")
            if len(image) > MAX_EDIT_IMAGES:
                raise InvalidRequestError(
                    f"at most {MAX_EDIT_IMAGES} images are allowed",
                    param="image",
                )
            body: dict = {"prompt": prompt, "response_format": "b64_json"}
            if size:
                body["size"] = size
            if seed is not None:
                body["seed"] = seed
            if steps is not None:
                body["steps"] = steps
            if lora:
                body["lora"] = lora
            req = parse_image_request(
                body,
                default_size=None,
                limits=_CLI_LIMITS,
                family="klein",
            )
            client, base, engine = resolve()
            if client is not None and base is not None:
                files = [("image", (path.name, path.read_bytes(), "application/octet-stream")) for path in image]
                result = _wait_for_job(
                    client,
                    base,
                    client.post(
                        f"{base}/v1/jobs/images/edits",
                        data={k: (v if k == "lora" else str(v)) for k, v in body.items()},
                        files=files,
                        timeout=30.0,
                    ),
                )
            else:
                assert engine is not None
                images = [Image.open(path).convert("RGB") for path in image]
                result = engine.edit(
                    req.prompt,
                    images,
                    width=req.width,
                    height=req.height,
                    seed=req.seed,
                    steps=req.steps,
                    loras=req.loras,
                )
            _write_png(output, result.png)
            if verbose:
                _verbose(result, req.seed)
        except Flux3Error as exc:
            _exit_for(exc)

    @cli.command("prop")
    def prop_cmd(
        image: Path | None = typer.Argument(None, exists=True, dir_okay=False, readable=True),
        prompt: str = typer.Option("", "--prompt", "-p"),
        resume: str | None = typer.Option(None, "--resume"),
        output: Path = typer.Option(Path("props"), "--output", "-o"),
    ) -> None:
        """Build a Three.js prop from an image or resume a saved turnaround."""
        from flux3.prop3d import ARTIFACTS, valid_job_id

        if (image is None) == (resume is None) or (resume is not None and prompt):
            _exit_for(InvalidRequestError("provide an image and optional prompt, or --resume JOB_ID"))
        if resume is not None and not valid_job_id(resume):
            _exit_for(InvalidRequestError("invalid prop job ID"))
        try:
            client, base, _engine = resolve(require_ready=False)
            if client is None or base is None:
                raise ServerError("3D Prop requires flux3 serve")
            with closing(client):
                if image is not None:
                    with image.open("rb") as reference:
                        response = client.post(f"{base}/v1/jobs/props", files={"image": (image.name, reference)},
                                               data={"prompt": prompt})
                else:
                    response = client.post(f"{base}/v1/jobs/{resume}/prop/resume")
                if response.is_error:
                    _result_from_http(response)
                job = response.json()
                job_id = job["id"]
                if not valid_job_id(job_id):
                    raise ServerError("server returned an invalid prop job ID")
                job_path = f"/v1/jobs/{job_id}"
                deadline = time.monotonic() + JOB_WAIT_SECONDS
                last = None
                while True:
                    line = _job_status_line(job)
                    if job.get("stage"):
                        line += f" · {job['stage']}"
                    if line != last:
                        typer.echo(line, err=True)
                        last = line
                    if job['status'] == 'failed':
                        raise _error_from_job_error(job.get('error') or {})
                    if job['status'] == 'cancelled':
                        raise ServerError("job was cancelled")
                    if job['status'] == 'succeeded':
                        break
                    if time.monotonic() >= deadline:
                        raise ServerError(f"timed out waiting for {job['id']}", status_code=504)
                    time.sleep(JOB_POLL_INTERVAL_S)
                    response = client.get(base + job_path)
                    if response.is_error:
                        _result_from_http(response)
                    job = response.json()
                destination = output / job_id
                destination.mkdir(parents=True, exist_ok=True)
                for name in sorted(ARTIFACTS):
                    artifact = f"{job_path}/prop/{name}"
                    if artifact in job['result']['artifacts']:
                        response = client.get(base + artifact, timeout=30.0)
                        if response.is_error:
                            _result_from_http(response)
                        (destination / name).write_bytes(response.content)
                typer.echo(str(destination / "model.ts"))
        except Flux3Error as exc:
            _exit_for(exc)
        except (OSError, httpx.HTTPError) as exc:
            _exit_for(ServerError(str(exc)))

    @cli.command()
    def serve(
        port: int = typer.Option(_port(), "--port"),
        stack: str | None = typer.Option(None, "--stack"),
    ) -> None:
        from flux3.serve import run_serve

        try:
            run_serve(port=port, stack=stack)
        except Flux3Error as exc:
            _exit_for(exc)

    @cli.command("stacks")
    def stacks_cmd() -> None:
        try:
            client, base, _engine = resolve(require_ready=False)
            assert client is not None and base is not None
            response = client.get(f"{base}/v1/models", timeout=30.0)
            if response.status_code >= 400:
                _result_from_http(response)
            body = response.json()
            for row in body.get("data") or []:
                mark = " (loaded)" if row.get("loaded") else ""
                typer.echo(f"{row['id']}{mark}")
        except Flux3Error as exc:
            _exit_for(exc)

    @cli.command("stack")
    def stack_cmd(name: str = typer.Argument(...)) -> None:
        try:
            client, base, _engine = resolve(require_ready=False)
            assert client is not None and base is not None
            response = client.post(
                f"{base}/v1/stacks/load",
                json={"id": name},
                timeout=None,
            )
            if response.status_code >= 400:
                _result_from_http(response)
            body = response.json()
            typer.echo(body.get("id", name))
        except Flux3Error as exc:
            _exit_for(exc)

    return cli


app = build_app()
