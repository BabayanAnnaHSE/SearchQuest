from fastapi.testclient import TestClient
from app.api import create_app


class TestAdapter:
    info = {'mode': 'demo', 'version': 'test', 'quality_gate': 'BLOCKED'}

    def predict(self, scenario, answer):
        return 'partial'


def test_api(tmp_path):
    log = tmp_path / 'requests.jsonl'
    with TestClient(create_app(TestAdapter, log)) as c:
        assert c.get('/health').status_code == 200
        cases = c.get('/scenarios').json()
        assert len(cases) == 30
        assert 'reference_answer' not in cases[0]
        assert c.get('/model-info').json()['quality_gate'] == 'BLOCKED'
        sid = cases[0]['scenario_id']
        r = c.post('/predict', json={'scenario_id': sid, 'answer': 'private test text'})
        assert r.status_code == 200
        assert r.json()['provisional'] is True
        assert r.headers['X-Request-ID']
        assert c.post('/predict', json={'scenario_id': sid, 'answer': ' '}).status_code == 422
        assert c.post('/predict', json={'scenario_id': 'unknown', 'answer': 'x'}).status_code == 404
        assert c.post('/predict', json={'scenario_id': sid, 'answer': 'x'*2001}).status_code == 422
        assert c.get('/metrics').json()['requests'] == 4
    assert 'private test text' not in log.read_text()


def test_unavailable(tmp_path):
    def unavailable():
        raise RuntimeError('private detail')
    with TestClient(create_app(unavailable, tmp_path / 'log')) as c:
        assert c.get('/model-info').status_code == 503
        r = c.post('/predict', json={'scenario_id': 'GEN01', 'answer': 'test'})
        assert r.status_code == 503
        assert 'private detail' not in r.text
