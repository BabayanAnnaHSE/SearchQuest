"""Оценка двух заранее выбранных runs на неизменном eval."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from app.input_validation import validate_input
from app.reference_features import ReferenceFeatures  # Для загрузки обученной модели

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['correct', 'partial', 'incorrect']
COLUMNS = ['text', 'answer', 'reference_answer', 'required_elements']


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess(model, cases, scenarios, reference):
    lookup = scenarios.set_index('scenario_id')
    rows = []
    for case in cases.to_dict('records'):
        sid, answer = case['scenario_id'], case['answer']
        error = validate_input(sid, answer, lookup.index)
        critical = False
        if error:
            prediction = 'invalid'
        else:
            s = lookup.loc[sid]
            critical = str(s['critical']).lower() == 'true'
            text = s['question'] + ' [SEP] ' + answer
            x = pd.DataFrame([{'text': text, 'answer': answer,
                               'reference_answer': s['reference_answer'],
                               'required_elements': s['required_elements']}], columns=COLUMNS) if reference else [text]
            prediction = str(model.predict(x)[0])
        rows.append({**case, 'prediction': prediction, 'critical': critical, 'input_error': error or ''})
    df = pd.DataFrame(rows)
    valid = df[df.label.isin(LABELS)]
    invalid = df[df.label == 'invalid']
    metrics = {
        'accuracy': float(accuracy_score(valid.label, valid.prediction)),
        'macro_f1': float(f1_score(valid.label, valid.prediction, labels=LABELS, average='macro', zero_division=0)),
        'valid_count': len(valid), 'invalid_count': len(invalid),
        'invalid_passed': int((invalid.prediction == 'invalid').sum()),
        'critical_false_correct': int(((valid.label == 'incorrect') & (valid.prediction == 'correct') & valid.critical).sum()),
    }
    matrix = pd.DataFrame(confusion_matrix(valid.label, valid.prediction, labels=LABELS), index=LABELS, columns=LABELS)
    return metrics, df, matrix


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
    hashes = {k.replace('_path', '_hash'): sha256(p) for k,p in paths.items()}
    cases = pd.read_csv(paths['eval_path'], keep_default_na=False)
    scenarios = pd.read_csv(paths['scenarios_path'])
    out = ROOT / 'artifacts' / 'eval'
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for role, run_id, reference in [('baseline', args.baseline_run, False), ('candidate', args.candidate_run, True)]:
        run = mlflow.get_run(run_id)
        for key, value in hashes.items():
            if run.data.tags.get(key) != value:
                raise ValueError(f'{role}: хеш {key} отличается от сохранённого в MLflow. Проверь версии файлов.')
        model = mlflow.sklearn.load_model(f'runs:/{run_id}/model')
        metrics, df, matrix = assess(model, cases, scenarios, reference)
        row = {'role': role, 'source_run_id': run_id, **metrics}
        with mlflow.start_run(run_name=f'eval_{role}') as evaluation:
            mlflow.set_tags({'source_run_id': run_id, **hashes})
            mlflow.log_metrics(metrics)
            row['eval_run_id'] = evaluation.info.run_id
            df.to_csv(out / f'{role}_predictions.csv', index=False)
            matrix.to_csv(out / f'{role}_confusion_matrix.csv')
            mlflow.log_artifact(str(out / f'{role}_predictions.csv'))
            mlflow.log_artifact(str(out / f'{role}_confusion_matrix.csv'))
        results.append(row)
    report = {'hashes': hashes, 'results': results}
    (out / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(results).to_csv(out / 'metrics.csv', index=False)
    print(pd.DataFrame(results).drop(columns=['source_run_id','eval_run_id']).to_string(index=False))


if __name__ == '__main__':
    main()
