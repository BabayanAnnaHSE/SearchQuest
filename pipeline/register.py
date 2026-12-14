"""Register evaluated versions without promoting blocked models."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import mlflow
import yaml
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
NAME = 'SearchQuestClassifier'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', default='artifacts/final_eval/release_gate.json')
    args = parser.parse_args()
    load_dotenv(ROOT / '.env')
    params = yaml.safe_load((ROOT / 'params.yaml').read_text(encoding='utf-8'))
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', params['mlflow']['tracking_uri']))
    client = MlflowClient()
    report_path = ROOT / args.report
    report = json.loads(report_path.read_text(encoding='utf-8'))
    threshold = float(params['quality_gate']['min_macro_f1'])
    if report['threshold'] != threshold:
        raise ValueError('Порог в отчёте не совпадает с конфигурацией')
    paths = {k.replace('_path', '_hash'): ROOT / params['data'][k] for k in ['train_path', 'validation_path', 'scenarios_path', 'eval_path']}
    paths['eval_v2_hash'] = ROOT / 'eval/eval_v2.csv'
    for key, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != report['hashes'][key]:
            raise ValueError(f'Данные изменились: {key}')
    manifest = {'registered_model': NAME, 'threshold': threshold, 'versions': {}}
    for role in ['baseline', 'candidate']:
        run_id = report[f'{role}_run_id']
        run = client.get_run(run_id)
        if run.info.status != 'FINISHED':
            raise ValueError(f'Run {run_id} не завершён')
        rows = [r for r in report['results'] if r['role'] == role]
        if len(rows) != 2 or {r['eval_set'] for r in rows} != {'regression_v1', 'holdout_v2'} or any(r['source_run_id'] != run_id for r in rows):
            raise ValueError('Отчёт не соответствует модели')
        for row in rows:
            ev = client.get_run(row['eval_run_id'])
            if ev.info.status != 'FINISHED' or ev.data.tags.get('source_run_id') != run_id or ev.data.tags.get('eval_hash') != row['eval_hash']:
                raise ValueError('Не подтверждён оценочный run')
            if abs(ev.data.metrics['macro_f1'] - row['macro_f1']) > 1e-8:
                raise ValueError('Метрика не совпадает с MLflow')
            if bool(ev.data.metrics['gate_passed']) != bool(row['passed']):
                raise ValueError('Статус проверки не совпадает с MLflow')
        passed = all(r['passed'] for r in rows)
        if passed != report['decisions'][role]:
            raise ValueError('Противоречивый отчёт gate')
        # Повторный запуск не создаёт дубликаты версий.
        existing = [v for v in client.search_model_versions(f"name = '{NAME}'") if v.run_id == run_id]
        mv = max(existing, key=lambda v: int(v.version)) if existing else mlflow.register_model(f'runs:/{run_id}/model', NAME)
        status = 'PASS' if passed else 'BLOCKED'
        tags = {'role': role, 'quality_gate': status, 'release_status': 'not_promoted', 'source_run_id': run_id}
        tags.update({r['eval_set'] + '_macro_f1': str(r['macro_f1']) for r in rows})
        for key, value in tags.items():
            client.set_model_version_tag(NAME, mv.version, key, value)
        client.set_registered_model_alias(NAME, role, mv.version)
        manifest['versions'][role] = {'version': str(mv.version), 'run_id': run_id, 'quality_gate': status, 'evaluation': rows}
        print(f'{role}: version={mv.version}, gate={status}, alias={role}')
    # Регистрация и выпуск — разные операции. Не трогаем production-алиас.
    manifest['production_alias_changed'] = False
    dest = ROOT / 'artifacts/registry_manifest.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Registry updated. Production alias unchanged.')
    print('Report:', dest)


if __name__ == '__main__':
    main()
