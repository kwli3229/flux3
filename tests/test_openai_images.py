import base64
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from flux3.api import create_app
from tests.fake_engine import FakeEngine, BoomEngine, tiny_png_bytes


def test_standard_generation_returns_completed_png():
    with TestClient(create_app(FakeEngine())) as client:
        response = client.post('/v1/images/generations', json={
            'prompt': 'fox', 'model': 'flux-3-klein', 'response_format': 'b64_json', 'n': 1,
        })
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {'created', 'data'}
        assert Image.open(BytesIO(base64.b64decode(body['data'][0]['b64_json']))).format == 'PNG'


def test_standard_generation_failure_and_unsupported_options():
    with TestClient(create_app(BoomEngine())) as client:
        assert client.post('/v1/images/generations', json={'prompt': 'fox'}).status_code == 500
        response = client.post('/v1/images/generations', json={'prompt': 'fox', 'quality': 'hd'})
        assert response.status_code == 400
        assert response.json()['error']['param'] == 'quality'


def test_alpha_mask_and_dimension_validation():
    class Capture(FakeEngine):
        def edit(self, *args, **kwargs):
            self.pixels = list(kwargs['mask'].getdata())
            return super().edit(*args, **kwargs)

    engine = Capture()
    image = BytesIO()
    Image.new('RGB', (3, 1)).save(image, format='PNG')
    mask = Image.new('RGBA', (3, 1))
    mask.putdata([(90, 90, 90, 0), (90, 90, 90, 255), (90, 90, 90, 128)])
    buffer = BytesIO()
    mask.save(buffer, format='PNG')
    with TestClient(create_app(engine)) as client:
        response = client.post('/v1/images/edits', data={'prompt': 'fox'}, files={
            'image': ('image.png', image.getvalue(), 'image/png'),
            'mask': ('mask.png', buffer.getvalue(), 'image/png'),
        })
        assert response.status_code == 200
        assert engine.pixels == [(255, 255, 255), (0, 0, 0), (127, 127, 127)]
        response = client.post('/v1/images/edits', data={'prompt': 'fox'}, files={
            'image': ('image.png', tiny_png_bytes(), 'image/png'),
            'mask': ('mask.png', buffer.getvalue(), 'image/png'),
        })
        assert response.status_code == 400
        assert response.json()['error']['param'] == 'mask'
