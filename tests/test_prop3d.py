import fcntl
import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner
from PIL import Image

from flux3 import prop3d
from flux3.api import create_app
from flux3.cli import build_app
from flux3.jobs import JobStore
from tests.fake_engine import FakeEngine, tiny_png_bytes
from tests.test_stack_queue import enqueue, wait_done


def test_prop_turnaround_holds_worker_and_gpu_lock(tmp_path, monkeypatch):
    monkeypatch.setenv('FLUX3_PROP_DIR', str(tmp_path / 'artifacts'))
    lock_path = tmp_path / 'gpu.lock'
    monkeypatch.setenv('FLUX3_SOURCE_GPU_LOCK', str(lock_path))
    monkeypatch.setattr(prop3d, 'forge_root', lambda: tmp_path)
    entered = threading.Event()
    proceed = threading.Event()
    calls = []
    build_attempts = []

    def assert_gpu_locked():
        with lock_path.open('a') as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def vision(engine, instructions, *images, tokens):
        assert_gpu_locked()
        assert engine.stack_id == prop3d.CHAT
        calls.append(len(images))
        if len(images) == 1:
            entered.set()
            assert proceed.wait(3)
            return {'name': 'Lamp', 'view': 'side', 'edit_prompt': 'Show the lamp from the side.'}
        return {'componentTree': [{'id': 'lamp'}]}

    def forge(root, output, script, *args):
        assert_gpu_locked()
        if script.endswith('new_sculpt_spec.py'):
            (output / 'scaffold.json').write_text(json.dumps({
                'suitability': '', 'scores': {}, 'silhouette': {}, 'materials': [],
                'componentTree': [], 'assumptions': [], 'preSpecAssessment': {},
                'qualityContract': {}, 'lightingFromPhoto': [], 'lookDevTargets': {},
            }))
        else:
            assert json.loads((output / 'spec.json').read_text())['componentTree'] == [{'id': 'lamp'}]
            build_attempts.append(output)
            if len(build_attempts) == 1:
                raise RuntimeError('temporary Forge failure')
            (output / 'building.ts').write_text('// fixture')

    monkeypatch.setattr(prop3d, '_vision', vision)
    monkeypatch.setattr(prop3d, '_forge', forge)
    engine = FakeEngine()
    monkeypatch.setattr(FakeEngine, 'chat_backend', lambda self: (self.stack, 'http://unused'), raising=False)
    store = JobStore()
    with TestClient(create_app(engine, store)) as client:
        response = client.post('/v1/jobs/props', files={'image': ('lamp.png', tiny_png_bytes())})
        assert response.status_code == 202
        job_id = response.json()['id']
        try:
            assert entered.wait(2)
            following = enqueue(store, prop3d.EDIT)
            assert following.status == 'queued'
            assert client.get(f'/v1/jobs/{job_id}').json()['stage'] == 'analyzing reference'
            assert client.post('/v1/stacks/load', json={'id': prop3d.EDIT}).status_code == 409
            assert client.post(f'/v1/jobs/{job_id}/prop/resume').status_code == 409
            assert client.post('/v1/chat/completions', json={
                'model': prop3d.CHAT, 'messages': [{'role': 'user', 'content': 'Hello'}],
            }).status_code == 409
            assert_gpu_locked()
        finally:
            proceed.set()
        wait_done(following)
        failed = client.get(f'/v1/jobs/{job_id}').json()
        assert failed['status'] == 'failed', failed
        response = client.post(f'/v1/jobs/{job_id}/prop/resume')
        assert response.status_code == 202, response.json()
        job_id = response.json()['id']
        wait_done(store.get(job_id))
        result = client.get(f'/v1/jobs/{job_id}').json()
        assert result['status'] == 'succeeded', result
        assert result['result']['review_status'] == 'unreviewed_blockout'
        assert client.get(f'/v1/jobs/{job_id}/prop/model.ts').content == b'// fixture'
        assert client.get(f'/v1/jobs/{job_id}/prop/scaffold.json').status_code == 404
        assert calls == [1, 2]
        assert engine.switch_calls == [prop3d.CHAT, prop3d.EDIT, prop3d.CHAT, prop3d.EDIT]
        cli = build_app(
            http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(
                lambda req: httpx.Response(200, content=client.get(req.url.path).content)
                if req.method == 'GET' else httpx.Response(202, json=result)
            )),
            base_url_factory=lambda: 'http://test',
        )
        destination = tmp_path / 'downloads'
        command = CliRunner().invoke(cli, ['prop', '--resume', job_id, '-o', str(destination)])
        assert command.exit_code == 0, command.output
        assert (destination / job_id / 'model.ts').read_text() == '// fixture'
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_prop_releases_gpu_lock_on_failure(tmp_path, monkeypatch):
    lock_path = tmp_path / 'gpu.lock'
    monkeypatch.setenv('FLUX3_SOURCE_GPU_LOCK', str(lock_path))

    def fail(*args, **kwargs):
        raise RuntimeError('failed')

    monkeypatch.setattr(prop3d, '_build_prop', fail)
    with pytest.raises(RuntimeError, match='failed'):
        prop3d.build_prop(FakeEngine(), 'job', Image.new('RGB', (1, 1)), '', steps=4, seed=None, stage=None)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
