import time

import pytest
from types import SimpleNamespace

from fastapi.testclient import TestClient

from flux3.api import create_app
from flux3.source import SourceStore, workflow_sha256
from flux3.video_job_records import save_record
from tests.fake_engine import FakeEngine, tiny_png_bytes


@pytest.mark.parametrize("include_parent", [True, False])
def test_extend_uses_parent_prompt_then_instruction_and_survives_restart(monkeypatch, tmp_path, include_parent):
    monkeypatch.setenv('FLUX3_SOURCE_DIR', str(tmp_path))
    engine = FakeEngine(); engine.stack_id = '10eros-max-turbo-beta7'
    sources = SourceStore(); seen = []

    def payload(prompt, instruction=None):
        ck = 'ckpt_' + 'c'*32
        sid = sources.create(workflow={}, inputs=[], metadata={'prompt':prompt, 'checkpoint_id':ck,
                             **({'longtake': {'extension_prompt': instruction}} if instruction else {}),
                             'dependencies':{'workflow_sha256':workflow_sha256({})}}, mp4=b'raw clip')
        return {'source_id':sid,'checkpoint_id':ck,'frame_count':73}

    def render(**options):
        seen.append(options)
        return {**payload(options['prompt'], options['extension_prompt']), 'overlap_frames': options['overlap_frames']}

    monkeypatch.setattr(engine, 'continue_shot', render, raising=False)
    root = SimpleNamespace(id='job_'+'a'*32, stack=engine.stack_id, seed=123, created=1,
                           parent_job_id=None,prompt='A red canoe drifts on the lake.')
    save_record(root,payload(root.prompt))
    parent_id=root.id; previous=root.prompt
    def poster_frame(clip, *, frame_index):
        assert frame_index == 22
        return b'poster:' + clip
    monkeypatch.setattr('flux3.video.mp4_first_frame_jpeg', poster_frame)
    for i,instruction in enumerate(['Reveal a dock.', 'A heron lands on the dock.']):
        with TestClient(create_app(engine)) as client:
            url=f'/v1/jobs/{parent_id}/extend'
            if i:
                assert client.get(f'/v1/jobs/{parent_id}/jpeg').content == b'poster:raw clip'
            if i==0:
                res=client.post(url,json={'prompt':instruction,'refiner_steps':3,'include_parent_prompt':include_parent})
            else:
                res=client.post(url,data={'prompt':instruction,'ancestor_depth':'null','refiner':'synctile','refiner_steps':'4','include_parent_prompt':str(include_parent).lower()},
                                files={'ref_image':('bird.png',tiny_png_bytes(),'image/png')})
            assert res.status_code==202, res.text
            location=res.headers['Location']
            for _ in range(100):
                job=client.get(location).json()
                if job['status'] not in ('running','queued'): break
                time.sleep(.01)
            assert job['status']=='succeeded', job
            assert job['parent_job_id']==parent_id
            expected = (f'Previous shot (already happened): {previous}\n\n'
                        f'Continue from its final moment, without a cut. What happens next: {instruction}')
            if not include_parent:
                expected = ('Continue directly from the supplied video tail, without a cut or restarting the action. '
                            f'What happens next: {instruction}')
                assert previous not in expected
            assert 'include_parent_prompt' not in seen[-1]
            previous = instruction
            assert seen[-1]['prompt']==expected and seen[-1]['extension_prompt']==instruction
            assert seen[-1]['ancestor_depth']==('all' if i==0 else None)
            assert len(seen[-1]['still_bytes'])==i
            assert seen[-1]['refiner_steps'] == 3+i
            assert seen[-1]['refiner'] == ('synctile' if i else None)
            poster = client.get(location+'/jpeg')
            assert poster.headers['content-type'] == 'image/jpeg' and poster.content == b'poster:raw clip'
            assert client.get(location+'/video').content==b'raw clip'
            parent_id=job['id']
