"""Offline CI: verify saved evaluation lineage and recompute release decision.
A blocked model remains blocked; --expect validates the documented outcome in CI.
"""
import argparse
import hashlib
import json
from pathlib import Path
import yaml
from pipeline.validate import gate

ROOT = Path(__file__).resolve().parents[1]


def check():
    params = yaml.safe_load((ROOT / 'params.yaml').read_text(encoding='utf-8'))
    report = json.loads((ROOT / 'artifacts/final_eval/release_gate.json').read_text(encoding='utf-8'))
    threshold = float(params['quality_gate']['min_macro_f1'])
    if report['threshold'] != threshold:
        raise ValueError('Threshold mismatch')
    paths = {k.replace('_path', '_hash'): ROOT / v for k, v in params['data'].items()}
    paths['eval_v2_hash'] = ROOT / 'eval/eval_v2.csv'
    for key, path in paths.items():
        raw = path.read_bytes(); lf = raw.replace(b'\r\n', b'\n')
        if report['hashes'][key] not in {hashlib.sha256(b).hexdigest() for b in (raw, lf, lf.replace(b'\n', b'\r\n'))}:
            raise ValueError('Data hash mismatch: ' + key)
    decisions = {}
    for role in ('baseline', 'candidate'):
        rows = [r for r in report['results'] if r['role'] == role]
        if len(rows) != 2 or {r['eval_set'] for r in rows} != {'regression_v1', 'holdout_v2'}:
            raise ValueError('Invalid eval sets')
        for row in rows:
            key = 'eval_hash' if row['eval_set'] == 'regression_v1' else 'eval_v2_hash'
            if row['eval_hash'] != report['hashes'][key] or row['source_run_id'] != report[role + '_run_id']:
                raise ValueError('Evaluation lineage mismatch')
            if gate(row, threshold)[1] != row['passed']:
                raise ValueError('Stored decision mismatch')
        decisions[role] = all(gate(r, threshold)[1] for r in rows)
    if decisions != report['decisions'] or decisions['candidate'] != report['passed']:
        raise ValueError('Stored release decision mismatch')
    return decisions['candidate']


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--expect', choices=['PASS', 'BLOCKED'])
    a = p.parse_args()
    status = 'PASS' if check() else 'BLOCKED'
    print('QUALITY GATE:', status)
    raise SystemExit(int(status != a.expect) if a.expect else int(status != 'PASS'))
