"""Real HTTP smoke test; does not assume ML classification is always correct."""
import argparse
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--mode', choices=['demo', 'production'], default='demo')
    parser.add_argument('--version')
    args = parser.parse_args()

    def call(path, body=None):
        payload = json.dumps(body).encode() if body is not None else None
        req = Request(args.url.rstrip('/') + path, data=payload,
                      headers={'Content-Type': 'application/json'})
        try:
            with urlopen(req, timeout=180) as r:
                return r.status, json.load(r), r.headers
        except HTTPError as r:
            return r.code, json.load(r), r.headers

    assert call('/health')[0] == 200
    code, info, _ = call('/version')
    assert code == 200, info
    assert info['mode'] == args.mode, info
    if args.version:
        assert info['version'] == args.version, info
    if args.mode == 'production':
        assert info['quality_gate'] == 'PASS', info
    code, cases, _ = call('/scenarios')
    assert code == 200 and len(cases) == 30
    code, result, headers = call('/predict', {'scenario_id': cases[0]['scenario_id'], 'answer': 'Проверю связь и заряд рации'})
    assert code == 200, result
    assert result['prediction'] in ('correct', 'partial', 'incorrect')
    assert result['model_version'] == info['version']
    assert result['request_id'] == headers['X-Request-ID']
    assert call('/predict', {'scenario_id': cases[0]['scenario_id'], 'answer': ''})[0] == 422
    assert call('/predict', {'scenario_id': 'UNKNOWN', 'answer': 'test'})[0] == 404
    print('SMOKE PASS', json.dumps({'version': info['version'], 'mode': info['mode'], 'quality_gate': info['quality_gate'], 'request_id': result['request_id']}, ensure_ascii=False))
    print('METRICS', call('/metrics')[1])


if __name__ == '__main__':
    main()
