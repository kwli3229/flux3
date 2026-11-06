from __future__ import annotations

import base64
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image

from flux3.constants import JOB_TTL_SECONDS, MAX_QUEUED_JOBS
from flux3.engine import Engine, EngineResult
from flux3.errors import RateLimitError, ServerError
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
    images: list[Image.Image] | None = None
    result: dict | None = None
    error: dict | None = None
    finished_at: float | None = None


class JobStore:
    def __init__(
        self,
        *,
        max_queued: int = MAX_QUEUED_JOBS,
        ttl_s: float = JOB_TTL_SECONDS,
        id_factory: Callable[[], str] | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self._max_queued = max_queued
        self._ttl_s = ttl_s
        self._id_factory = id_factory or (lambda: f"job_{uuid.uuid4().hex}")
        self._time = time_fn or time.time
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._jobs: dict[str, Job] = {}
        self._queue: deque[str] = deque()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._engine: Engine | None = None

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
                images=list(images) if images is not None else None,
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
            job.images = None
            job.finished_at = self._time()
            return job

    def to_dict(self, job: Job) -> dict:
        with self._lock:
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
                "kind": job.kind,
                "status": job.status,
                "queue_position": position,
                "result": job.result,
                "error": job.error,
            }

    def _expire_locked(self) -> None:
        now = self._time()
        dead = [
            jid
            for jid, job in self._jobs.items()
            if job.finished_at is not None and now - job.finished_at >= self._ttl_s
        ]
        for jid in dead:
            self._jobs.pop(jid, None)
