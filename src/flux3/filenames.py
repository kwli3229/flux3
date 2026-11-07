from __future__ import annotations

from datetime import datetime


def filename_stem(job_id: str, created: int) -> str:
    dt = datetime.fromtimestamp(created)
    return f"{dt:%y}Y{dt:%m}M{dt:%d}-{job_id[:12]}"
