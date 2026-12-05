import asyncio
import base64

import pytest

from flux3 import chat_media
from flux3.maya_chat import validate_chat
from flux3.stack import load_stack
from flux3.errors import InvalidRequestError

MODEL = 'qwen4-35b-a3b-uncensored-nvfp4-basalt'
DATA = base64.b64encode(b'media fixture').decode()


def payload(part):
    return {'messages': [{'role': 'user', 'content': [part]}]}


def test_video_forwarded_and_audio_transcribed(monkeypatch):
    video = {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,' + DATA, 'max_frames': 8}}
    audio = {'type': 'input_audio', 'input_audio': {'data': DATA, 'format': 'wav'}}
    p = payload(video)
    p['messages'][0]['content'].append(audio)
    p = validate_chat(p, load_stack(MODEL))
    monkeypatch.setattr(chat_media, '_transcribe', lambda data: 'Hello from audio')
    asyncio.run(chat_media.prepare_audio(p))
    assert p['messages'][0]['content'] == [video, {'type': 'text', 'text': 'Audio transcript:\nHello from audio'}]


@pytest.mark.parametrize('part', [
    {'type': 'video_url', 'video_url': {'url': '/etc/passwd'}},
    {'type': 'video_url', 'video_url': {'url': 'http://localhost/private'}},
    {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,' + DATA, 'fps': float('nan')}},
    {'type': 'input_audio', 'input_audio': {'data': '!!!', 'format': 'wav'}},
    {'type': 'input_audio', 'input_audio': {'data': DATA, 'format': []}},
])
def test_invalid_media_rejected(part):
    with pytest.raises(InvalidRequestError):
        validate_chat(payload(part), load_stack(MODEL))


def test_media_rejected_for_maya_and_assistant():
    p = payload({'type': 'input_audio', 'input_audio': {'data': DATA, 'format': 'wav'}})
    with pytest.raises(InvalidRequestError):
        validate_chat(p, load_stack('inkling-2-mini-ud-q4-xl-maya'))
    p['messages'][0]['role'] = 'assistant'
    with pytest.raises(InvalidRequestError):
        validate_chat(p, load_stack(MODEL))


def test_corrupt_audio_fails_decode():
    pytest.importorskip('faster_whisper')
    with pytest.raises(InvalidRequestError):
        chat_media._transcribe(b'not an audio file')
