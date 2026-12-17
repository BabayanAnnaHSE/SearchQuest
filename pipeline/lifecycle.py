"""Воспроизводимый pipeline SearchQuest. Запуск из корня: python -m pipeline.lifecycle <step>."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'runtime'
LABELS = ['correct', 'partial', 'incorrect']
NAME = 'SearchQuestClassifier'


def config():
    return yaml.safe_load((ROOT / 'params.yaml').read_text(encoding='utf-8'))


def paths():
    return {**{k.replace('_path', '_hash'): ROOT / v for k, v in config()['data'].items()},
            'eval_v2_hash': ROOT / 'eval/eval_v2.csv'}


def hashes():
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths().items()}


def code_hash():
    files = ['pipeline/lifecycle.py', 'pipeline/evaluate.py', 'pipeline/evaluate_embeddings.py',
             'pipeline/validate.py', 'app/reference_features.py', 'app/embedding_features.py',
             'app/input_validation.py', 'params.yaml', 'requirements.txt', 'requirements-embeddings.txt']
    return hashlib.sha256(b''.join((ROOT / p).read_bytes() for p in files)).hexdigest()


def save(name, value):
    WORK.mkdir(exist_ok=True)
    path = WORK / name
    # Атомарная запись: прерванный процесс не оставляет частично записанный JSON.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=WORK, delete=False) as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        tmp = Path(f.name)
    tmp.replace(path)


def read(name):
    return json.loads((WORK / name).read_text(encoding='utf-8'))


def verify(report):
    if report['hashes'] != hashes() or report['code_hash'] != code_hash():
        raise ValueError('Данные, параметры или код изменились: повторите prepare и последующие шаги')


def tracking():
    import mlflow
    load_dotenv(ROOT / '.env')
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', config()['mlflow']['tracking_uri']))
    mlflow.set_experiment(config()['mlflow']['experiment_name'])
    return mlflow


def prepare():
    """Проверяем схему данных и фиксируем их происхождение."""
    from app.input_validation import validate_input
    from pipeline.evaluate_embeddings import check_holdout
    p = paths()
    scenarios = pd.read_csv(p['scenarios_hash'], keep_default_na=False)
    required = {'scenario_id', 'question', 'reference_answer', 'required_elements', 'critical', 'category'}
    if not required.issubset(scenarios.columns) or scenarios.scenario_id.duplicated().any():
        raise ValueError('Некорректная схема scenarios.csv')
    if scenarios[list(required)].astype(str).apply(lambda c: c.str.strip().eq('')).any().any():
        raise ValueError('Пустые обязательные поля scenarios.csv')
    frames = {}
    for key in ['train_hash', 'validation_hash', 'eval_hash', 'eval_v2_hash']:
        frame = pd.read_csv(p[key], keep_default_na=False)
        if not {'id', 'scenario_id', 'answer', 'label'}.issubset(frame.columns) or frame.id.duplicated().any():
            raise ValueError(f'Некорректная схема: {key}')
        expected = set(LABELS + (['invalid'] if key.startswith('eval') else []))
        if set(frame.label) != expected:
            raise ValueError(f'Некорректные классы: {key}')
        for row in frame.itertuples():
            invalid = bool(validate_input(row.scenario_id, row.answer, scenarios.scenario_id.tolist()))
            if invalid != (row.label == 'invalid'):
                raise ValueError(f'Ошибка входа или разметки: {row.id}')
        frames[key] = frame
    check_holdout(frames['eval_v2_hash'], [frames[k] for k in ['eval_hash', 'train_hash', 'validation_hash']], scenarios)
    report = {'hashes': hashes(), 'code_hash': code_hash(),
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'counts': {k: len(v) for k, v in frames.items()}, 'scenarios': len(scenarios)}
    save('prepare.json', report)
    print('PREPARE: OK', report['counts'])


def train():
    """Воспроизводим baseline и выбранный embedding C10 без повторного подбора."""
    import sklearn
    import mlflow.sklearn
    from importlib.metadata import version
    from mlflow.models import infer_signature
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score
    from app.reference_features import ReferenceFeatures
    from app.embedding_features import EmbeddingFeatures, MODEL_ID, REVISION
    prepared = read('prepare.json')
    verify(prepared)
    mlflow = tracking()
    cfg = config()
    p = paths()
    scenarios = pd.read_csv(p['scenarios_hash'])
    columns = ['text', 'answer', 'reference_answer', 'required_elements']
    def dataset(key):
        df = pd.read_csv(p[key]).merge(scenarios, on='scenario_id', validate='many_to_one')
        df['text'] = df.question + ' [SEP] ' + df.answer
        return df[columns], df.label
    X, y = dataset('train_hash')
    V, vy = dataset('validation_hash')
    seed = cfg['project']['random_state']
    chosen = cfg.get('release_candidate', {})
    c = float(chosen.get('C', 10))
    weight = float(chosen.get('similarity_weight', .25))
    char_range = tuple(chosen.get('char_ngram_range', [3, 5]))
    max_iter = int(chosen.get('max_iter', 1000))
    baseline = Pipeline([('tfidf', TfidfVectorizer(ngram_range=tuple(cfg['baseline']['ngram_range']))),
                         ('classifier', MultinomialNB(alpha=cfg['baseline']['alpha']))])
    features = ColumnTransformer([
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=char_range), 'text'),
        ('ref', Pipeline([('similarity', ReferenceFeatures()), ('scale', StandardScaler())]), columns[1:]),
        ('semantic', Pipeline([('embedding', EmbeddingFeatures()), ('scale', StandardScaler())]), columns[1:])
    ], transformer_weights={'ref': weight, 'semantic': weight})
    candidate = Pipeline([('features', features), ('classifier', LogisticRegression(C=c, max_iter=max_iter, random_state=seed))])
    runs = {}
    for role, model, x, v in [('baseline', baseline, X.text.tolist(), V.text.tolist()), ('candidate', candidate, X, V)]:
        with mlflow.start_run(run_name=f'pipeline_{role}') as run:
            mlflow.set_tags({**prepared['hashes'], 'git_commit': prepared['git_commit'],
                             'pipeline_code_hash': prepared['code_hash'], 'features_version': 'embedding_v1' if role == 'candidate' else 'word_v1'})
            model_params = {'alpha': cfg['baseline']['alpha'], 'ngram_range': str(cfg['baseline']['ngram_range'])} if role == 'baseline' else {
                'C': c, 'embedding_model': MODEL_ID, 'embedding_revision': REVISION,
                'similarity_weight': weight, 'char_ngram_range': str(char_range), 'max_iter': max_iter,
                'torch_version': version('torch'), 'sentence_transformers_version': version('sentence-transformers'),
                'transformers_version': version('transformers')}
            mlflow.log_params({**model_params, 'random_state': seed, 'train_size': len(X), 'validation_size': len(V),
                               'python_version': platform.python_version(), 'sklearn_version': sklearn.__version__})
            model.fit(x, y)
            pred = model.predict(v)
            metrics = {'accuracy': float(accuracy_score(vy, pred)),
                       'macro_f1': float(f1_score(vy, pred, labels=LABELS, average='macro', zero_division=0))}
            mlflow.log_metrics(metrics)
            for f in ['params.yaml', 'requirements.txt', 'requirements-embeddings.txt', 'pipeline/lifecycle.py']:
                mlflow.log_artifact(str(ROOT / f))
            if role == 'candidate':
                example = X.iloc[:2].copy()
                mlflow.sklearn.log_model(model, 'model', input_example=example,
                    signature=infer_signature(example, model.predict(example)), code_paths=[str(ROOT / 'app')],
                    pip_requirements=['scikit-learn=='+sklearn.__version__, 'numpy=='+version('numpy'),
                                      'pandas=='+pd.__version__, 'torch=='+version('torch').split('+')[0],
                                      'sentence-transformers=='+version('sentence-transformers'),
                                      'transformers=='+version('transformers'), 'huggingface-hub=='+version('huggingface-hub'),
                                      'mlflow=='+mlflow.__version__])
            else:
                # Явная сигнатура для одномерного входа, чтобы не повторить прежнее предупреждение.
                import numpy as np
                example = np.asarray(x[:2], dtype=str)
                mlflow.sklearn.log_model(model, 'model', signature=infer_signature(example, model.predict(example)),
                    pip_requirements=['scikit-learn=='+sklearn.__version__, 'numpy=='+version('numpy'), 'mlflow=='+mlflow.__version__])
            runs[role] = {'run_id': run.info.run_id, **metrics}
            print('TRAIN:', role, runs[role])
    save('train.json', {**prepared, 'runs': runs})


def evaluate():
    """Оцениваем обе версии на обоих фиксированных наборах."""
    import mlflow.sklearn
    from pipeline.evaluate import assess
    from app.embedding_features import MODEL_ID, REVISION
    report = read('train.json')
    verify(report)
    mlflow = tracking()
    scenarios = pd.read_csv(paths()['scenarios_hash'])
    rows = []
    for role in ['baseline', 'candidate']:
        run_id = report['runs'][role]['run_id']
        run = mlflow.get_run(run_id)
        if run.info.status != 'FINISHED' or any(run.data.tags.get(k) != v for k, v in report['hashes'].items()):
            raise ValueError('Несовместимый исходный run')
        if role == 'candidate' and (run.data.params.get('embedding_model') != MODEL_ID or run.data.params.get('embedding_revision') != REVISION):
            raise ValueError('Несовместимая версия энкодера')
        model = mlflow.sklearn.load_model(f'runs:/{run_id}/model')
        for name, key in [('regression_v1', 'eval_hash'), ('holdout_v2', 'eval_v2_hash')]:
            cases = pd.read_csv(paths()[key], keep_default_na=False)
            metrics, predictions, matrix = assess(model, cases, scenarios, role == 'candidate')
            with mlflow.start_run(run_name=f'pipeline_{name}_{role}') as evaluation:
                mlflow.set_tags({'source_run_id': run_id, 'eval_hash': report['hashes'][key], 'pipeline_code_hash': report['code_hash']})
                mlflow.log_metrics(metrics)
                with tempfile.TemporaryDirectory() as tmp:
                    dest = Path(tmp)
                    predictions.to_csv(dest / 'predictions.csv', index=False)
                    matrix.to_csv(dest / 'confusion_matrix.csv')
                    mlflow.log_artifacts(str(dest))
                rows.append({'role': role, 'eval_set': name, 'source_run_id': run_id,
                             'eval_run_id': evaluation.info.run_id, 'eval_hash': report['hashes'][key], **metrics})
    save('evaluation.json', {**report, 'results': rows})
    print(pd.DataFrame(rows)[['role', 'eval_set', 'accuracy', 'macro_f1']].to_string(index=False))


def validate(strict=False):
    """Фиксируем решение и регистрируем обе версии без выпуска."""
    from pipeline.validate import gate
    from mlflow.tracking import MlflowClient
    report = read('evaluation.json')
    verify(report)
    mlflow = tracking()
    client = MlflowClient()
    threshold = float(config()['quality_gate']['min_macro_f1'])
    decisions, versions = {}, {}
    for role in ['baseline', 'candidate']:
        run_id = report['runs'][role]['run_id']
        rows = [r for r in report['results'] if r['role'] == role]
        if len(rows) != 2 or {r['eval_set'] for r in rows} != {'regression_v1', 'holdout_v2'}:
            raise ValueError('Нет двух проверок для ' + role)
        for row in rows:
            ev = client.get_run(row['eval_run_id'])
            if ev.info.status != 'FINISHED' or ev.data.tags.get('source_run_id') != run_id or ev.data.tags.get('eval_hash') != row['eval_hash']:
                raise ValueError('Неверная связь оценочного run')
            for key in ['macro_f1', 'invalid_count', 'invalid_passed', 'critical_false_correct']:
                if abs(ev.data.metrics[key] - row[key]) > 1e-8:
                    raise ValueError('Метрика не совпадает с MLflow: ' + key)
            row['checks'], row['passed'] = gate(row, threshold)
        passed = all(r['passed'] for r in rows)
        decisions[role] = passed
        existing = [v for v in client.search_model_versions(f"name = '{NAME}'") if v.run_id == run_id]
        mv = max(existing, key=lambda v: int(v.version)) if existing else mlflow.register_model(f'runs:/{run_id}/model', NAME)
        status = 'PASS' if passed else 'BLOCKED'
        for k, v in {'role': role, 'quality_gate': status, 'source_run_id': run_id}.items():
            client.set_model_version_tag(NAME, mv.version, k, v)
        client.set_registered_model_alias(NAME, role, mv.version)
        versions[role] = {'version': str(mv.version), 'run_id': run_id, 'quality_gate': status}
        print(f'{role}: QUALITY GATE: {status}; Registry version={mv.version}')
    save('gate.json', {**report, 'threshold': threshold, 'decisions': decisions, 'versions': versions,
                       'passed': decisions['candidate']})
    if not decisions['candidate'] and strict:
        raise SystemExit(1)


def publish():
    """Только успешный gate разрешает изменить production-алиас."""
    from mlflow.tracking import MlflowClient
    from pipeline.validate import gate
    report = read('gate.json')
    verify(report)
    threshold = float(config()['quality_gate']['min_macro_f1'])
    rows = [r for r in report['results'] if r['role'] == 'candidate']
    if report['threshold'] != threshold or not report['passed'] or len(rows) != 2 or not all(gate(r, threshold)[1] for r in rows):
        raise SystemExit('PUBLISH BLOCKED: quality gate not passed')
    tracking()
    client = MlflowClient()
    selected = report['versions']['candidate']
    for row in rows:
        ev = client.get_run(row['eval_run_id'])
        expected_hash = report['hashes']['eval_hash' if row['eval_set'] == 'regression_v1' else 'eval_v2_hash']
        if ev.info.status != 'FINISHED' or ev.data.tags.get('source_run_id') != selected['run_id'] or ev.data.tags.get('eval_hash') != expected_hash:
            raise SystemExit('PUBLISH BLOCKED: evaluation lineage mismatch')
        for key in ['macro_f1', 'invalid_count', 'invalid_passed', 'critical_false_correct']:
            if abs(ev.data.metrics[key] - row[key]) > 1e-8:
                raise SystemExit('PUBLISH BLOCKED: metric mismatch')
    version = client.get_model_version(NAME, selected['version'])
    if version.run_id != selected['run_id'] or version.tags.get('quality_gate') != 'PASS':
        raise SystemExit('PUBLISH BLOCKED: Registry mismatch')
    # MLflow 2.17.2 may return INVALID_PARAMETER_VALUE for an absent alias.
    # Read the alias map instead; do not suppress genuine registry errors.
    previous = client.get_registered_model(NAME).aliases.get('production')
    previous = str(previous) if previous is not None else None
    current = str(version.version)
    if previous != current:
        client.set_registered_model_alias(NAME, 'production', current)
    client.set_model_version_tag(NAME, version.version, 'release_status', 'promoted')
    # При повторе не теряем ссылку на предыдущий production.
    if previous == current and (WORK / 'production.json').exists():
        old = read('production.json')
        if old.get('version') == str(version.version):
            previous = old.get('previous_version')
    save('production.json', {'registered_model': NAME, 'version': str(version.version), 'run_id': version.run_id,
                             'previous_version': previous, 'hashes': report['hashes'], 'threshold': threshold})
    print('PUBLISH: production version', version.version)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['prepare', 'train', 'evaluate', 'validate', 'publish'])
    parser.add_argument('--strict', action='store_true', help='Вернуть код 1 при блокировке validate')
    args = parser.parse_args()
    if args.step == 'validate':
        validate(args.strict)
    else:
        globals()[args.step]()


if __name__ == '__main__':
    main()
