from __future__ import annotations

import asyncio
import base64
import math
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass

from PIL import Image

from flux3.constants import JOB_TTL_SECONDS, MAX_QUEUED_JOBS
from flux3.engine import Engine, EngineResult, VideoResult
from flux3.errors import Flux3Error, RateLimitError, ServerError, error_body
from flux3.filenames import filename_stem
from flux3.video_job_records import save_record
from flux3.lora import LoraSpec


def image_payload(result: EngineResult, *, created: int | None = None) -> dict:
    return {
        "created": int(time.time()) if created is None else created,
        "data": [
            {
                "b64_json": base64.b64encode(result.png).decode("ascii"),
                "revised_prompt": result.revised_prompt,
            }
        ],
        "size": f"{result.width}x{result.height}",
        "output_format": "png",
    }


def video_payload(result: VideoResult, *, created: int | None = None) -> dict:
    payload = {
        "created": int(time.time()) if created is None else created,
        "data": [
            {
                "b64_json": base64.b64encode(result.webm).decode("ascii"),
                "revised_prompt": result.revised_prompt,
            }
        ],
        "size": f"{result.width}x{result.height}",
        "output_format": "mp4",
        "mime_type": "video/mp4",
        "fps": result.fps,
        "frame_count": result.frame_count,
        "poster_b64": base64.b64encode(result.poster).decode("ascii"),
    }
    if result.checkpoint_id:
        payload["checkpoint_id"] = result.checkpoint_id
    if result.source_id:
        payload["source_id"] = result.source_id
    return payload


@dataclass
class Job:
    id: str
    kind: str
    created: int
    status: str
    prompt: str
    width: int | None
    height: int | None
    seed: int | None
    steps: int
    loras: tuple[LoraSpec, ...] = ()
    negative_prompt: str | None = None
    strength: float | None = None
    images: list[Image.Image] | None = None
    mask: Image.Image | None = None
    inpainting_mask_invert: bool = False
    frames: int | None = None
    first_frame: Image.Image | None = None
    last_frame: Image.Image | None = None
    mode: str = "generate"
    ref_images: list[Image.Image] | None = None
    refiner: str | None = None
    refiner_steps: int | None = None
    stack: str = ""
    result: dict | None = None
    error: dict | None = None
    finished_at: float | None = None
    source_id: str | None = None
    extension: dict | None = None
    parent_job_id: str | None = None
    stage: str | None = None
    prop_resume_from: str | None = None


class JobStore:
    def __init__(
        self,
        *,
        max_queued: int = MAX_QUEUED_JOBS,
        ttl_s: float = JOB_TTL_SECONDS,
        cancel_cooldown_s: float | None = None,
        id_factory: Callable[[], str] | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self._max_queued = max_queued
        self._ttl_s = ttl_s
        if cancel_cooldown_s is None:
            try:
                cancel_cooldown_s = float(os.environ.get("FLUX3_CANCEL_COOLDOWN_SECONDS", "1"))
            except ValueError as exc:
                raise ValueError("FLUX3_CANCEL_COOLDOWN_SECONDS must be a finite non-negative number") from exc
        if not math.isfinite(cancel_cooldown_s) or cancel_cooldown_s < 0:
            raise ValueError("FLUX3_CANCEL_COOLDOWN_SECONDS must be a finite non-negative number")
        self._cancel_cooldown_s = cancel_cooldown_s
        self._id_factory = id_factory or (lambda: f"job_{uuid.uuid4().hex}")
        self._time = time_fn or time.time
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._jobs: dict[str, Job] = {}
        self._queue: deque[str] = deque()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._engine: Engine | None = None
        self._engine_reserved = False
        self._chat_requests = 0
        self._next_chat = False
        self._next_chat_token: str | None = None

    @asynccontextmanager
    async def reserve_next_chat(self, stack_id: str):
        """Hold the GPU for an Ask batch at the next render boundary."""
        with self._cv:
            if self._next_chat:
                raise ServerError("a chat request is already scheduled next", status_code=409)
            self._next_chat = True
        try:
            while True:
                with self._cv:
                    idle = not self._engine_reserved and not self._chat_requests and not any(
                        job.status == "running" for job in self._jobs.values()
                    )
                if idle:
                    break
                await asyncio.sleep(0.1)
            engine = self._engine
            assert engine is not None
            if engine.stack_id != stack_id or not engine.is_ready():
                switching = asyncio.create_task(asyncio.to_thread(engine.switch, stack_id))
                try:
                    await asyncio.shield(switching)
                except asyncio.CancelledError:
                    # Keep the GPU reserved until the switch thread has exited.
                    await asyncio.gather(switching, return_exceptions=True)
                    raise
                except Flux3Error:
                    raise
                except Exception as exc:
                    raise ServerError(str(exc), status_code=503) from exc
            with self._cv:
                self._next_chat_token = uuid.uuid4().hex
                token = self._next_chat_token
            yield token
        finally:
            with self._cv:
                self._next_chat_token = None
                self._next_chat = False
                self._cv.notify_all()

    @contextmanager
    def reserve_chat(self, next_token: str | None = None, *, stack_id: str | None = None, allow_switch: bool = True):
        """Share the loaded chat backend, keeping it resident for all admitted requests."""
        with self._cv:
            switching = stack_id is not None and (
                self._engine.stack_id != stack_id or not self._engine.is_ready()
            )
            if switching and not allow_switch:
                raise ServerError("active stack changed", status_code=409)
            if switching and (self._chat_requests or self._next_chat):
                raise ServerError("engine is busy; wait until idle", status_code=409)
            if self._chat_requests >= 8:
                raise RateLimitError("at most 8 chat requests may be outstanding")
            if next_token is not None:
                if next_token != self._next_chat_token or self._chat_requests:
                    raise ServerError("Ask batch reservation is unavailable", status_code=409)
            elif self._next_chat or self._engine_reserved or self._queue or any(
                job.status == "running" for job in self._jobs.values()
            ):
                raise ServerError("engine is busy; wait until idle", status_code=409)
            self._chat_requests += 1
            if switching:
                self._engine_reserved = True
        try:
            yield switching
        finally:
            with self._cv:
                if switching:
                    self._engine_reserved = False
                self._chat_requests -= 1
                self._cv.notify_all()

    @asynccontextmanager
    async def reserve_chat_backend(self, stack_id: str, next_token: str | None = None, *, allow_switch: bool = True):
        """Admit atomically, switching only while idle, and pin through response cleanup."""
        with self.reserve_chat(next_token, stack_id=stack_id, allow_switch=allow_switch) as switching:
            engine = self._engine
            assert engine is not None
            if switching:
                task = asyncio.create_task(asyncio.to_thread(engine.switch, stack_id))
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    # A cancelled await cannot stop the loader thread.
                    await asyncio.gather(task, return_exceptions=True)
                    raise
                except Flux3Error:
                    raise
                except Exception as exc:
                    raise ServerError(str(exc), status_code=503) from exc
                with self._cv:
                    self._engine_reserved = False
            yield engine.chat_backend()

    @contextmanager
    def reserve_engine(self):
        """Keep direct API operations and queued renders from changing each other's stack."""
        with self._cv:
            if self._next_chat or self._engine_reserved or self._chat_requests or self._queue or any(
                job.status == "running" for job in self._jobs.values()
            ):
                raise ServerError("engine is busy; queue a render with model or wait until idle", status_code=409)
            self._engine_reserved = True
        try:
            yield
        finally:
            with self._cv:
                self._engine_reserved = False
                self._cv.notify_all()

    def switch_stack(self, stack_id: str) -> None:
        engine = self._engine
        assert engine is not None
        with self.reserve_engine():
            if engine.stack_id != stack_id or not engine.is_ready():
                engine.switch(stack_id)

    def enqueue(
        self,
        *,
        kind: str,
        prompt: str,
        width: int | None,
        height: int | None,
        seed: int | None,
        steps: int,
        loras: tuple[LoraSpec, ...] = (),
        images: list[Image.Image] | None = None,
        negative_prompt: str | None = None,
        strength: float | None = None,
        mask: Image.Image | None = None,
        inpainting_mask_invert: bool = False,
        frames: int | None = None,
        first_frame: Image.Image | None = None,
        last_frame: Image.Image | None = None,
        mode: str = "generate",
        ref_images: list[Image.Image] | None = None,
        refiner: str | None = None,
        refiner_steps: int | None = None,
        stack: str = "",
        extension: dict | None = None,
        parent_job_id: str | None = None,
        prop_resume_from: str | None = None,
    ) -> Job:
        with self._cv:
            self._expire_locked()
            if len(self._queue) >= self._max_queued:
                raise RateLimitError("queue is full")
            job = Job(
                id=self._id_factory(),
                kind=kind,
                created=int(self._time()),
                status="queued",
                prompt=prompt,
                width=width,
                height=height,
                seed=seed,
                steps=steps,
                loras=loras,
                negative_prompt=negative_prompt,
                strength=strength,
                images=list(images) if images is not None else None,
                mask=mask,
                inpainting_mask_invert=inpainting_mask_invert,
                frames=frames,
                first_frame=first_frame,
                last_frame=last_frame,
                mode=mode,
                ref_images=list(ref_images) if ref_images else None,
                refiner=refiner,
                refiner_steps=refiner_steps,
                stack=stack,
                extension=extension, parent_job_id=parent_job_id,
                prop_resume_from=prop_resume_from,
            )
            self._jobs[job.id] = job
            self._queue.append(job.id)
            self._cv.notify()
            return job

    def get(self, job_id: str) -> Job | None:
        with self._cv:
            self._expire_locked()
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job:
        with self._cv:
            self._expire_locked()
            job = self._jobs.get(job_id)
            if job is None:
                raise ServerError("job not found", status_code=404)
            if job.status != "queued":
                raise ServerError("job is not queued", status_code=409)
            try:
                self._queue.remove(job.id)
            except ValueError:
                pass
            job.status = "cancelled"
            job.extension = None
            job.images = None
            job.mask = None
            job.first_frame = None
            job.last_frame = None
            job.ref_images = None
            job.finished_at = self._time()
            return job

    def to_dict(self, job: Job) -> dict:
        with self._cv:
            position = None
            if job.status == "queued":
                try:
                    position = list(self._queue).index(job.id)
                except ValueError:
                    position = None
            return {
                "id": job.id,
                "object": "job",
                "created": job.created,
                "filename_stem": filename_stem(job.id, job.created),
                "kind": job.kind,
                **({'parent_job_id':job.parent_job_id} if job.parent_job_id else {}),
                "stack": job.stack,
                "seed": job.seed,
                "status": job.status,
                "queue_position": position,
                **({"stage": job.stage} if job.stage else {}),
                "result": job.result,
                "error": job.error,
            }

    def list_jobs(self) -> list[Job]:
        with self._cv:
            self._expire_locked()
            cutoff = self._time() - self._cancel_cooldown_s
            jobs = [
                job for job in self._jobs.values()
                if job.status != "cancelled" or job.finished_at is None or job.finished_at > cutoff
            ]
        jobs.sort(key=lambda job: job.created, reverse=True)
        return jobs

    def to_list_item(self, job: Job) -> dict:
        body = self.to_dict(job)
        body["result"] = None
        body["prompt"] = job.prompt
        revised = None
        if job.status == "succeeded" and isinstance(job.result, dict):
            data = job.result.get("data")
            if isinstance(data, list) and data:
                value = data[0].get("revised_prompt") if isinstance(data[0], dict) else None
                if isinstance(value, str):
                    revised = value
        body["revised_prompt"] = revised
        return body

    def _expire_locked(self) -> None:
        now = self._time()
        dead = [
            jid
            for jid, job in self._jobs.items()
            if job.finished_at is not None and now - job.finished_at >= self._ttl_s
        ]
        for jid in dead:
            self._jobs.pop(jid, None)

    def start_worker(self, engine: Engine) -> None:
        if self._thread is not None:
            return
        self._engine = engine
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="flux3-jobs", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2)
        self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = self._take()
            if job is None:
                continue
            self._execute(job)

    def _take(self) -> Job | None:
        with self._cv:
            while (not self._queue or self._engine_reserved or self._chat_requests or self._next_chat) and not self._stop.is_set():
                self._expire_locked()
                self._cv.wait(timeout=60)
            self._expire_locked()
            if self._stop.is_set() or not self._queue:
                return None
            jid = self._queue.popleft()
            job = self._jobs[jid]
            if job.status != "queued":
                return None
            job.status = "running"
            return job

    def _execute(self, job: Job) -> None:
        engine = self._engine
        assert engine is not None
        images = job.images
        mask = job.mask
        first_frame = job.first_frame
        last_frame = job.last_frame
        mode = job.mode
        ref_images = job.ref_images
        job.images = None
        job.mask = None
        job.first_frame = None
        job.last_frame = None
        job.ref_images = None
        try:
            if job.kind != "prop3d" and job.stack and (engine.stack_id != job.stack or not engine.is_ready()):
                engine.switch(job.stack)
            if job.kind == "prop3d":
                from flux3.prop3d import build_prop

                assert images and len(images) == 1

                def stage(value: str) -> None:
                    with self._cv:
                        job.stage = value

                payload = build_prop(engine, job.id, images[0], job.prompt,
                                     steps=job.steps, seed=job.seed, stage=stage,
                                     resume_from=job.prop_resume_from)
            elif job.extension is not None:
                options, job.extension = job.extension, None
                payload = engine.continue_shot(prompt=job.prompt, frames=job.frames,
                                               seed=job.seed, **options)
            elif job.kind == "video":
                assert job.width is not None and job.height is not None
                assert job.frames is not None
                result_v = engine.video(
                    job.prompt,
                    width=job.width,
                    height=job.height,
                    seed=job.seed,
                    steps=job.steps,
                    frames=job.frames,
                    first_frame=first_frame,
                    last_frame=last_frame,
                    mode=mode,
                    ref_images=ref_images,
                    **({'refiner': job.refiner} if job.refiner else {}),
                    **({'refiner_steps': job.refiner_steps} if job.refiner_steps is not None else {}),
                    loras=job.loras,
                )
                payload = video_payload(result_v)
                job.source_id = result_v.source_id
            elif job.kind == "generate":
                assert job.width is not None
                assert job.height is not None
                result = engine.generate(
                    job.prompt,
                    width=job.width,
                    height=job.height,
                    seed=job.seed,
                    steps=job.steps,
                    loras=job.loras,
                    negative_prompt=job.negative_prompt,
                )
                payload = image_payload(result)
            else:
                assert images is not None
                result = engine.edit(
                    job.prompt,
                    images,
                    width=job.width,
                    height=job.height,
                    seed=job.seed,
                    steps=job.steps,
                    loras=job.loras,
                    negative_prompt=job.negative_prompt,
                    strength=job.strength,
                    mask=mask,
                    inpainting_mask_invert=job.inpainting_mask_invert,
                )
                payload = image_payload(result)
            if job.kind == 'video' and payload.get('source_id') and payload.get('checkpoint_id'):
                save_record(job, payload)
            with self._cv:
                job.status = "succeeded"
                job.result = payload
                job.finished_at = self._time()
        except Flux3Error as exc:
            self._fail(job, error_body(exc)["error"])
        except Exception as exc:
            self._fail(job, error_body(ServerError(str(exc)))["error"])
        finally:
            job.extension = None

    def _fail(self, job: Job, error: dict) -> None:
        with self._cv:
            job.status = "failed"
            job.error = error
            job.finished_at = self._time()
