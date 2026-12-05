import pytest
from flux3 import loops


def test_compound_checkpoint_and_reloop(tmp_path):
    p = tmp_path / 'run.db'
    loops.start(p, 'img2polygon', 'original.jpg', 200, {'worker': 'external:terra', 'reviewer': 'internal'})

    def current():
        return loops.task(loops.transact(p))

    def submit(output):
        token = current()['id']
        loops.transact(p, lambda s: loops.complete(s, token, output))

    submit({'angles': ['side', 'rear']})
    submit({'artifact': 'side.png'})
    token = current()['id']
    assert current()['angle'] == 'rear' and current()['route'] == 'external:terra'
    assert current()['id'] == token  # interrupted executor can retry
    submit({'artifact': 'rear.png'})
    with pytest.raises(ValueError, match='stale'):
        loops.transact(p, lambda s: loops.complete(s, token, {'artifact': 'duplicate'}))
    submit({'verdict': 'accept', 'evidence': 'views.jpg'})
    assert 'support_views' in current()['accepted']
    submit({'criteria': 'align shin within 2 px'})
    submit({'artifact': 'candidate-1'})
    verdict = dict(verdict='accept', evidence='mesh-check.json', geometry_ok=True, triangles=240)
    with pytest.raises(ValueError, match='budget'):
        submit(verdict)
    submit(dict(verdict, triangles=195))
    assert current() is None
    loops.transact(p, lambda s: loops.reloop(s, 'refine_polygon', 1))
    assert current()['step'] == 'measure_gap'
    submit({'criteria': 'improve ear outline'})
    submit({'artifact': 'candidate-2'})
    submit({'verdict': 'reject', 'evidence': 'ear obscured'})
    end = loops.transact(p)
    assert end['accepted']['refine_polygon'] == 'candidate-1'
    assert len(end['history']) == 3


def test_no_overwrite(tmp_path):
    p = tmp_path / 'checkpoint'
    p.write_bytes(b'old')
    with pytest.raises(FileExistsError):
        loops.start(p, 'img2polygon', 'ref', 100, {'worker': 'internal', 'reviewer': 'internal'})
    assert p.read_bytes() == b'old'
