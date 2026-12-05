import json
from types import SimpleNamespace

import pytest

from flux3 import supervisor
from flux3.api import _maya_capabilities
from flux3.chat_media import validate_part
from flux3.errors import InvalidRequestError
from flux3.stack import load_stack, _stack_from_data

MODEL = 'qwen4-35b-a3b-uncensored-nvfp4-basalt'
INKLING = 'inkling-2-mini-uncensored-nvfp4-basalt'


def test_basalt_context_validation():
    stack = load_stack(MODEL)
    assert stack.engine == 'basalt'
    assert stack.context == 786432
    assert stack.mmproj == ''
    for context in (True, 1023, 1048577):
        with pytest.raises(InvalidRequestError):
            _stack_from_data({'id': 'bad', 'family': 'text-basalt',
                              'basalt': {'model': 'pack.basalt', 'context': context}})


@pytest.mark.parametrize(('model', 'context', 'profile', 'vision'), [
    (MODEL, 786432, 'qwen4exp-40x256.prof', 'cpu'),
    (INKLING, 262144, 'inkling2-24x128.prof', 'dynamic'),
])
def test_basalt_supervisor_waits_for_loaded_health(tmp_path, monkeypatch, model, context, profile, vision):
    root, dist, models = tmp_path / 'engine', tmp_path / 'dist', tmp_path / 'models'
    stack = load_stack(model)
    assets = [root / '.venv/bin/python', dist / 'bin/basalt', dist / 'data/profiles' / profile, models / stack.model]
    if vision == 'cpu':
        assets.append(dist / 'bin/basalt-vision')
    for path in assets:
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
    assert config['models'][0]['alias'] == model
    assert config['models'][0]['max-context'] == context
    assert config['models'][0]['idle-unload'] == 300
    assert config['models'][0]['vision'] == vision
    engine = {'expert-profile': str(dist / 'data/profiles' / profile), 'vram-reserve-mib': 1024}
    if model == MODEL:
        engine.update({'resident-experts': True, 'ple-io': 'ram'})
    assert config['engine'] == engine
    assert config['server']['host'] == '127.0.0.1'
    assert calls[0][0][0] == str(dist / 'bin/basalt')
    assert calls[0][1]['start_new_session'] is True


def test_inkling_media_capabilities():
    stack = load_stack(INKLING)
    assert _maya_capabilities(stack)['input_modalities'] == ['text', 'image', 'audio']
    assert validate_part({'type': 'input_audio', 'input_audio': {'data': 'YQ==', 'format': 'wav'}}, 'user', stack)
    with pytest.raises(InvalidRequestError, match='video input is not supported by this stack'):
        validate_part({'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,YQ=='}}, 'user', stack)
