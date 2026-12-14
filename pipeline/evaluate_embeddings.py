"""Повторная оценка baseline и embedding-кандидата на двух наборах.

Старый eval — регрессионный; eval_v2 — новый синтетический holdout.
Порог берётся из params.yaml. Выпуск возможен только при PASS на обоих наборах.
Запуск из корня: python -m pipeline.evaluate_embeddings --baseline-run ID --candidate-run ID
"""
import argparse
import json
import os
import unicodedata
import re
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from dotenv import load_dotenv

from app.embedding_features import EmbeddingFeatures, MODEL_ID, REVISION
from pipeline.evaluate import assess, sha256, LABELS
from pipeline.validate import gate

ROOT = Path(__file__).resolve().parents[1]


def normalized(text):
    text = unicodedata.normalize('NFKC', str(text)).lower().replace('ё', 'е')
    return re.sub(r'[^\w]+', ' ', text).strip()


def check_holdout(new, others, scenarios):
    """Проверяем схему, идентификаторы, классы и точные пересечения."""
    required = {'id', 'scenario_id', 'answer', 'label', 'category'}
    if not required.issubset(new.columns) or new['id'].duplicated().any():
        raise ValueError('Некорректная схема или повторяющиеся ID в eval_v2')
    if set(new.label) != set(LABELS + ['invalid']):
        raise ValueError('В eval_v2 отсутствует обязательная категория')
    valid = new[new.label.isin(LABELS)]
    if not valid.scenario_id.isin(scenarios.scenario_id).all():
        raise ValueError('Неизвестный сценарий в валидных кейсах')
    keys = [(r.scenario_id, normalized(r.answer)) for r in valid.itertuples()]
    seen = {(r.scenario_id, normalized(r.answer)) for df in others for r in df.itertuples()}
    if len(set(keys)) != len(keys) or set(keys) & seen:
        raise ValueError('Дубли в новом контрольном наборе')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-run', required=True)
    parser.add_argument('--candidate-run', required=True)
    args = parser.parse_args()
    load_dotenv(ROOT / '.env')
    params = yaml.safe_load((ROOT / 'params.yaml').read_text(encoding='utf-8'))
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', params['mlflow']['tracking_uri']))
    mlflow.set_experiment(params['mlflow']['experiment_name'])
    paths = {k: ROOT / params['data'][k] for k in ['eval_path', 'scenarios_path', 'train_path', 'validation_path']}
    hashes = {k.replace('_path', '_hash'): sha256(p) for k, p in paths.items()}
    scenarios = pd.read_csv(paths['scenarios_path'])
    old = pd.read_csv(paths['eval_path'], keep_default_na=False)
    new_path = ROOT / 'eval' / 'eval_v2.csv'
    new = pd.read_csv(new_path, keep_default_na=False)
    check_holdout(new, [old, pd.read_csv(paths['train_path']), pd.read_csv(paths['validation_path'])], scenarios)
    threshold = float(params['quality_gate']['min_macro_f1'])
    models = {}
    for role, run_id, reference in [('baseline', args.baseline_run, False), ('candidate', args.candidate_run, True)]:
        run = mlflow.get_run(run_id)
        for key, value in hashes.items():
            if run.data.tags.get(key) != value:
                raise ValueError(f'{role}: хеш {key} не совпадает с исходным экспериментом')
        if run.info.status != 'FINISHED':
            raise ValueError(f'{role}: эксперимент не завершён успешно')
        if reference:
            if run.data.params.get('embedding_model') != MODEL_ID or run.data.params.get('embedding_revision') != REVISION:
                raise ValueError('Версия энкодера в локальном коде не совпадает с run')
        models[role] = (run_id, mlflow.sklearn.load_model(f'runs:/{run_id}/model'), reference)
    out = ROOT / 'artifacts' / 'final_eval'
    out.mkdir(parents=True, exist_ok=True)
    # Не оставляем старый итоговый gate, если новый запуск завершится ошибкой.
    (out / 'release_gate.json').unlink(missing_ok=True)
    rows = []
    for set_name, path, cases in [('regression_v1', paths['eval_path'], old), ('holdout_v2', new_path, new)]:
        dest = out / set_name
        dest.mkdir(exist_ok=True)
        set_hash = sha256(path)
        for role, (run_id, model, reference) in models.items():
            metrics, predictions, matrix = assess(model, cases, scenarios, reference)
            checks, passed = gate(metrics, threshold)
            row = {'eval_set': set_name, 'role': role, 'source_run_id': run_id,
                   'eval_hash': set_hash, **metrics, 'passed': bool(passed), 'checks': checks}
            predictions.to_csv(dest / f'{role}_predictions.csv', index=False)
            matrix.to_csv(dest / f'{role}_confusion_matrix.csv')
            with mlflow.start_run(run_name=f'{set_name}_{role}') as evaluation:
                mlflow.set_tags({**hashes, 'eval_hash': set_hash, 'original_eval_hash': hashes['eval_hash'],
                                 'eval_version': set_name, 'source_run_id': run_id})
                mlflow.log_param('min_macro_f1', threshold)
                mlflow.log_metrics({**metrics, 'gate_passed': int(passed)})
                for name, ok in checks.items():
                    mlflow.log_metric(f'gate_{name}', int(ok))
                mlflow.log_artifact(str(path), artifact_path='eval')
                mlflow.log_artifact(str(dest / f'{role}_predictions.csv'))
                mlflow.log_artifact(str(dest / f'{role}_confusion_matrix.csv'))
                row['eval_run_id'] = evaluation.info.run_id
            rows.append(row)
    decisions = {role: all(r['passed'] for r in rows if r['role'] == role) for role in models}
    result = {'threshold': threshold, 'hashes': {**hashes, 'eval_v2_hash': sha256(new_path)},
              'candidate_run_id': args.candidate_run, 'baseline_run_id': args.baseline_run,
              'results': rows, 'decisions': decisions, 'passed': decisions['candidate']}
    (out / 'release_gate.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    table = pd.DataFrame([{k:v for k,v in row.items() if k not in ('checks', 'eval_hash', 'source_run_id', 'eval_run_id')} for row in rows])
    table.to_csv(out / 'metrics.csv', index=False)
    print(table.to_string(index=False))
    for role, passed in decisions.items():
        print(f'{role}: QUALITY GATE: {"PASS" if passed else "BLOCKED"}')
    raise SystemExit(0 if decisions['candidate'] else 1)


if __name__ == '__main__':
    main()
