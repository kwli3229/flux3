import json
from types import SimpleNamespace

import pytest

from flux3 import supervisor
from flux3.errors import InvalidRequestError
from flux3.stack import load_stack, _stack_from_data

MODEL = 'qwen4-35b-a3b-uncensored-nvfp4-basalt'


def test_basalt_context_validation():
    stack = load_stack(MODEL)
    assert stack.engine == 'basalt'
    assert stack.context == 786432
    assert stack.mmproj == ''
    for context in (True, 1023, 1048577):
        with pytest.raises(InvalidRequestError):
            _stack_from_data({'id': 'bad', 'family': 'text-basalt',
                              'basalt': {'model': 'pack.basalt', 'context': context}})


def test_basalt_supervisor_waits_for_loaded_health(tmp_path, monkeypatch):
    root, dist, models = tmp_path / 'engine', tmp_path / 'dist', tmp_path / 'models'
    stack = load_stack(MODEL)
    for path in (root / '.venv/bin/python', dist / 'bin/basalt', dist / 'bin/basalt-vision',
                 dist / 'data/profiles/qwen4exp-40x256.prof', models / stack.model):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setenv('FLUX3_BASALT_ROOT', str(root))
    monkeypatch.setenv('FLUX3_BASALT_DIST', str(dist))
    monkeypatch.setattr(supervisor, 'models_dir', lambda: models)
    calls = []
    proc = SimpleNamespace()
    monkeypatch.setattr(supervisor.subprocess, 'Popen', lambda cmd, **kw: calls.append((cmd, kw)) or proc)
    def wait(url, predicate, **kwargs):
        assert not predicate(SimpleNamespace(status_code=200, json=lambda: {'loaded': False}))
        assert predicate(SimpleNamespace(status_code=200, json=lambda: {'loaded': True}))
    monkeypatch.setattr(supervisor, '_wait_http', wait)
    children = supervisor.start_maya(stack)
    assert children.maya is proc
    config = json.loads((root / '.flux3-logs/flux3-basalt.json').read_text())
    assert config['models'][0]['alias'] == MODEL
    assert config['models'][0]['max-context'] == 786432
    assert config['models'][0]['idle-unload'] == 300
    assert config['server']['host'] == '127.0.0.1'
    assert calls[0][1]['start_new_session'] is True
