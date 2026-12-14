"""Quality gate: успешный статус 0, блокировка 1."""
import argparse
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def gate(metrics, threshold):
    checks = {
        'macro_f1': metrics['macro_f1'] >= threshold,
        'invalid_input': metrics['invalid_count'] > 0 and metrics['invalid_passed'] == metrics['invalid_count'],
        'critical_false_correct': metrics['critical_false_correct'] == 0,
    }
    return checks, all(checks.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=['baseline', 'candidate'], default='candidate')
    args = parser.parse_args()
    params = yaml.safe_load((ROOT / 'params.yaml').read_text(encoding='utf-8'))
    out = ROOT / 'artifacts' / 'eval'
    report = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
    for key, expected in report['hashes'].items():
        path = ROOT / params['data'][key.replace('_hash', '_path')]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Отчёт устарел: изменился {path.name}')
    metrics = next(r for r in report['results'] if r['role'] == args.role)
    threshold = params['quality_gate']['min_macro_f1']
    checks, passed = gate(metrics, threshold)
    result = {'role': args.role, 'threshold': threshold, 'source_run_id': metrics['source_run_id'], 'checks': checks, 'passed': passed, 'metrics': metrics, 'hashes': report['hashes']}
    (out / f'gate_{args.role}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, ok in checks.items():
        print(f'{name}: {"PASS" if ok else "FAIL"}')
    print('QUALITY GATE: ' + ('PASS' if passed else 'BLOCKED'))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
