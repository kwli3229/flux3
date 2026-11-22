"""Durable, metadata-only index of completed, extendable video jobs."""
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from flux3.source import source_root


def record_path(job_id):
    if not re.fullmatch(r'job_[0-9a-f]{32}', job_id):
        raise FileNotFoundError(job_id)
    root = Path(os.environ.get('FLUX3_VIDEO_JOB_DIR', source_root() / 'jobs')).expanduser()
    return root / (job_id + '.json')


def read_record(job_id):
    try:
        return json.loads(record_path(job_id).read_text())
    except FileNotFoundError:
        return None


def source_poster(source_id, frame_index=0):
    from flux3.source import SourceStore
    from flux3.video import mp4_first_frame_jpeg
    from flux3.errors import ServerError

    store = SourceStore()
    if not re.fullmatch(r'src_[0-9a-f]{32}', source_id):
        raise ServerError('video source unavailable', status_code=404)
    cached = store.root / source_id / (f'poster-frame-{frame_index}.jpg' if frame_index else 'poster.jpg')
    try:
        return cached.read_bytes()
    except FileNotFoundError:
        pass
    try:
        manifest = store.load(source_id)
        jpeg = mp4_first_frame_jpeg((cached.parent / manifest['output']['stored_name']).read_bytes(),
                                    frame_index=frame_index)
    except (FileNotFoundError, ValueError) as exc:
        raise ServerError('video source unavailable', status_code=404) from exc
    tmp = cached.with_suffix('.' + uuid4().hex + '.tmp')
    tmp.write_bytes(jpeg)
    os.replace(tmp, cached)
    return jpeg


def save_record(job, payload):
    result = {k:v for k,v in payload.items() if k not in ('data','poster_b64')}
    result['data'] = [{'revised_prompt':job.prompt}]
    record = dict(id=job.id, object='job', kind='video', stack=job.stack, status='succeeded',
                  seed=job.seed, created=job.created, queue_position=None, error=None,
                  parent_job_id=job.parent_job_id, result=result)
    path = record_path(job.id); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.' + uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(record)); os.replace(tmp, path)
