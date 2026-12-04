from fastapi.testclient import TestClient

from flux3.api import create_app
from tests.fake_engine import FakeEngine


def test_ancestor_order_missing_parent_and_cycle(monkeypatch):
    ids = ['job_' + digit * 32 for digit in ('a', 'b', 'c')]
    records = {job_id: {'id': job_id, 'kind': 'video', 'status': 'succeeded',
                       'parent_job_id': ids[i + 1] if i < 2 else None,
                       'result': {'frame_count': 73}}
               for i, job_id in enumerate(ids)}
    monkeypatch.setattr('flux3.api.read_record', records.get)
    with TestClient(create_app(FakeEngine())) as client:
        result = client.get(f'/v1/jobs/{ids[0]}/ancestors')
        assert result.status_code == 200
        assert [row['id'] for row in result.json()['data']] == ids
        assert result.json()['missing_parent'] is None
        root = records.pop(ids[2])
        result = client.get(f'/v1/jobs/{ids[0]}/ancestors').json()
        assert len(result['data']) == 2
        assert result['missing_parent'] == ids[2]
        records[ids[2]] = root
        root['parent_job_id'] = ids[0]
        assert client.get(f'/v1/jobs/{ids[0]}/ancestors').status_code == 409
        assert client.get('/v1/jobs/job_' + 'd' * 32 + '/ancestors').status_code == 404
