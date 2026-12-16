from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from app.api import create_app
from pipeline.validate import gate
from pipeline.rollback import rollback

class Adapter:
    info = {'version': '2', 'mode': 'demo', 'quality_gate': 'BLOCKED'}
    def predict(self, scenario, answer):
        return 'partial'


def test_version_and_request_id(tmp_path):
    with TestClient(create_app(Adapter, tmp_path / 'log')) as c:
        assert c.get('/version').json()['version'] == '2'
        r = c.post('/predict', json={'scenario_id': 'GEN01', 'answer': 'test'})
        assert r.status_code == 200
        assert r.json()['request_id'] == r.headers['X-Request-ID']
        assert c.post('/predict', json={'scenario_id': 'GEN01', 'answer': {'bad': 1}}).status_code == 422


@pytest.mark.parametrize('f1, invalid, critical, expected', [(.75, 2, 0, True), (.74, 2, 0, False), (.9, 1, 0, False), (.9, 2, 1, False)])
def test_gate(f1, invalid, critical, expected):
    assert gate({'macro_f1': f1, 'invalid_count': 2, 'invalid_passed': invalid, 'critical_false_correct': critical}, .75)[1] == expected


class FakeRegistry:
    def __init__(self, status):
        self.current = '2'; self.status = status
    def get_model_version_by_alias(self, name, alias):
        return SimpleNamespace(version=self.current)
    def get_model_version(self, name, version):
        return SimpleNamespace(version=version, tags={'quality_gate': self.status, 'release_status': 'promoted'})
    def set_registered_model_alias(self, name, alias, version):
        self.current = version


def test_rollback_allowed():
    c = FakeRegistry('PASS')
    assert rollback(c, '1') == ('2', '1')
    assert c.current == '1'


def test_rollback_blocked():
    c = FakeRegistry('BLOCKED')
    with pytest.raises(ValueError):
        rollback(c, '1')
    assert c.current == '2'
