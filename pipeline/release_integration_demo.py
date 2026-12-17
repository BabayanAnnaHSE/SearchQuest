"""Synthetic integration test of real gate, registry, publish and rollback.

Run from the repository root: python -m pipeline.release_integration_demo
All generated data, SQLite tracking, model artifacts and runtime reports are
written into a unique temporary directory, never into the real project.
This is not evidence that any actual SearchQuest model is eligible for release.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from pipeline import lifecycle
from pipeline.evaluate import assess
from pipeline.rollback import rollback

EXPERIMENT = 'SearchQuest_SYNTHETIC_RELEASE_TEST'
CODE_FILES = (
    'pipeline/lifecycle.py', 'pipeline/evaluate.py',
    'pipeline/evaluate_embeddings.py', 'pipeline/validate.py',
    'app/reference_features.py', 'app/embedding_features.py',
    'app/input_validation.py', 'requirements.txt',
    'requirements-embeddings.txt',
)
SETS = (('regression_v1', 'eval_hash'), ('holdout_v2', 'eval_v2_hash'))
WORDS = {'correct': 'alpha', 'partial': 'beta', 'incorrect': 'gamma'}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def examples(prefix, per_class, include_invalid=False):
    rows = []
    for label, word in WORDS.items():
        for i in range(per_class):
            rows.append({'id': f'{prefix}_{word}_{i}', 'scenario_id': 'TEST01',
                         'answer': f'{word} {prefix} sample {i}', 'label': label})
    if include_invalid:
        rows.extend([
            {'id': f'{prefix}_empty', 'scenario_id': 'TEST01',
             'answer': '', 'label': 'invalid'},
            {'id': f'{prefix}_unknown', 'scenario_id': 'UNKNOWN',
             'answer': 'alpha', 'label': 'invalid'},
        ])
    return pd.DataFrame(rows)


def setup_workspace(project):
    root = Path(tempfile.mkdtemp(prefix='searchquest_release_test_')).resolve()
    for relative in CODE_FILES:
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project / relative, dest)
    config = yaml.safe_load((project / 'params.yaml').read_text(encoding='utf-8'))
    require(float(config['quality_gate']['min_macro_f1']) == .75,
            'Unexpected release threshold; stop rather than override it')
    # An absolute SQLite URI, including on Windows, with a unique database.
    uri = 'sqlite:///' + (root / 'release_test.db').as_posix()
    config['mlflow']['experiment_name'] = EXPERIMENT
    config['mlflow']['tracking_uri'] = uri
    (root / 'params.yaml').write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    scenarios = pd.DataFrame([{'scenario_id': 'TEST01', 'category': 'synthetic',
                              'question': 'Toy token classification',
                              'reference_answer': 'alpha', 'required_elements': 'alpha',
                              'critical': True}])
    frames = {'scenarios_path': scenarios,
              'train_path': examples('train', 4),
              'validation_path': examples('validation', 2),
              'eval_path': examples('setone', 2, True)}
    for key, frame in frames.items():
        p = root / config['data'][key]
        p.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(p, index=False)
    p = root / 'eval/eval_v2.csv'
    p.parent.mkdir(parents=True, exist_ok=True)
    examples('settwo', 2, True).to_csv(p, index=False)
    # No actual project .env, runtime, or datasets are used by release functions.
    lifecycle.ROOT = root
    lifecycle.WORK = root / 'runtime'
    os.environ['MLFLOW_TRACKING_URI'] = uri
    os.environ['MLFLOW_REGISTRY_URI'] = uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    artifact_root = root / 'artifacts'
    artifact_root.mkdir()
    client.create_experiment(EXPERIMENT, artifact_location=artifact_root.as_uri(),
                             tags={'synthetic_release_test': 'true'})
    mlflow.set_experiment(EXPERIMENT)
    print('SYNTHETIC TEST ONLY:', root, flush=True)
    print('Isolated SQLite:', uri, flush=True)
    return root, client


def model_and_input(train, role, strength=None):
    if role == 'baseline' or strength is None:
        model = DummyClassifier(strategy='constant', constant='incorrect')
        X = train.answer.to_numpy().reshape(-1, 1)
    else:
        model = Pipeline([
            ('features', ColumnTransformer([
                ('tokens', CountVectorizer(vocabulary=list(WORDS.values())), 'answer')
            ])),
            ('classifier', LogisticRegression(C=strength, max_iter=1000, random_state=42)),
        ])
        X = train[['answer']]
    model.fit(X, train.label)
    return model


def train_fixture(name, role, strength=None):
    paths = lifecycle.paths()
    train = pd.read_csv(paths['train_hash'], keep_default_na=False)
    model = model_and_input(train, role, strength)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({'synthetic_release_test': 'true', **lifecycle.hashes(),
                         'pipeline_code_hash': lifecycle.code_hash()})
        mlflow.log_params({'toy_model': type(model).__name__,
                           'C': strength if strength is not None else 'not_applicable'})
        mlflow.sklearn.log_model(model, 'model', pip_requirements=[
            'scikit-learn==' + sklearn.__version__, 'mlflow==' + mlflow.__version__])
        return run.info.run_id


def evaluate_fixture(root, run_id, role):
    """Use actual project assessment and actual model artifacts on toy cases."""
    model = mlflow.sklearn.load_model(f'runs:/{run_id}/model')
    paths = lifecycle.paths()
    scenarios = pd.read_csv(paths['scenarios_hash'], keep_default_na=False)
    rows = []
    for name, key in SETS:
        cases = pd.read_csv(paths[key], keep_default_na=False)
        metrics, predictions, matrix = assess(model, cases, scenarios, role == 'candidate')
        with mlflow.start_run(run_name=f'TOY_{name}_{role}') as run:
            digest = lifecycle.hashes()[key]
            mlflow.set_tags({'synthetic_release_test': 'true', 'source_run_id': run_id,
                             'eval_hash': digest, 'pipeline_code_hash': lifecycle.code_hash()})
            mlflow.log_metrics(metrics)
            report_dir = root / 'evaluation_artifacts' / run.info.run_id
            report_dir.mkdir(parents=True)
            predictions.to_csv(report_dir / 'predictions.csv', index=False)
            matrix.to_csv(report_dir / 'confusion_matrix.csv')
            mlflow.log_artifacts(str(report_dir))
            rows.append({'role': role, 'eval_set': name, 'source_run_id': run_id,
                         'eval_run_id': run.info.run_id, 'eval_hash': digest, **metrics})
    return rows


def stage_evaluation(root, baseline_id, candidate_id, baseline_rows):
    """Build the same report contract as lifecycle.evaluate, with toy results."""
    rows = [dict(row) for row in baseline_rows] + evaluate_fixture(root, candidate_id, 'candidate')
    lifecycle.save('evaluation.json', {
        'synthetic_release_test': True,
        'hashes': lifecycle.hashes(), 'code_hash': lifecycle.code_hash(),
        'runs': {'baseline': {'run_id': baseline_id}, 'candidate': {'run_id': candidate_id}},
        'results': rows,
    })
    return rows


def alias(client):
    version = client.get_registered_model(lifecycle.NAME).aliases.get('production')
    return None if version is None else str(version)


def expect_exit(function, expected):
    try:
        function()
    except SystemExit as exc:
        require(exc.code == expected, f'Unexpected SystemExit: {exc.code!r}')
    else:
        raise AssertionError(f'Expected SystemExit {expected!r}')


def main():
    root, client = setup_workspace(lifecycle.ROOT)
    evidence = {'synthetic_release_test': True, 'threshold': .75, 'checks': []}

    def record(name, **details):
        evidence['checks'].append({'name': name, 'passed': True, **details})
        print('PASS:', name, details, flush=True)

    baseline = train_fixture('TOY_BASELINE_BLOCKED', 'baseline')
    baseline_rows = evaluate_fixture(root, baseline, 'baseline')
    bad = train_fixture('TOY_CANDIDATE_BLOCKED', 'candidate')
    bad_rows = stage_evaluation(root, baseline, bad, baseline_rows)
    expect_exit(lambda: lifecycle.validate(strict=True), 1)
    bad_gate = lifecycle.read('gate.json')
    require(not bad_gate['passed'] and alias(client) is None, 'Blocked gate or alias mismatch')
    expect_exit(lifecycle.publish, 'PUBLISH BLOCKED: quality gate not passed')
    require(alias(client) is None, 'Blocked publication changed production')
    blocked = str(bad_gate['versions']['candidate']['version'])
    record('blocked_candidate_not_published', version=blocked,
           macro_f1=[r['macro_f1'] for r in bad_rows if r['role'] == 'candidate'])

    # First approved toy model; the registry initially has no production alias.
    good_a = train_fixture('TOY_CANDIDATE_A', 'candidate', strength=1.0)
    rows_a = stage_evaluation(root, baseline, good_a, baseline_rows)
    lifecycle.validate(strict=True)
    gate_a = lifecycle.read('gate.json')
    require(gate_a['passed'], 'First approved fixture failed')
    first = str(gate_a['versions']['candidate']['version'])
    lifecycle.publish()
    require(alias(client) == first, 'First publication did not set alias')
    require(lifecycle.read('production.json')['previous_version'] is None, 'First previous version must be null')
    record('first_publication', version=first,
           macro_f1=[r['macro_f1'] for r in rows_a if r['role'] == 'candidate'])

    # Second approved toy model, distinct run and classifier parameters.
    good_b = train_fixture('TOY_CANDIDATE_B', 'candidate', strength=5.0)
    rows_b = stage_evaluation(root, baseline, good_b, baseline_rows)
    lifecycle.validate(strict=True)
    gate_b = lifecycle.read('gate.json')
    second = str(gate_b['versions']['candidate']['version'])
    require(gate_b['passed'] and second != first, 'Second approved fixture failed')
    lifecycle.publish()
    require(alias(client) == second, 'Second publication did not set alias')
    require(str(lifecycle.read('production.json')['previous_version']) == first,
            'Previous production version not recorded')
    record('second_publication', version=second, previous=first,
           macro_f1=[r['macro_f1'] for r in rows_b if r['role'] == 'candidate'])

    # Repeat actual validate/publish without retraining or duplicate versions.
    lifecycle.validate(strict=True)
    lifecycle.publish()
    require(alias(client) == second and len(client.search_model_versions(f"name = '{lifecycle.NAME}'")) == 4,
            'Repeated release created extra versions or changed alias')
    require(str(lifecycle.read('production.json')['previous_version']) == first,
            'Repeated publish lost previous version')
    record('repeat_release_idempotent', version=second, registry_versions=4)

    # Rollback must reject a prior blocked version, then accept the approved one.
    try:
        rollback(client, blocked)
    except ValueError as exc:
        require('not approved and promoted' in str(exc), f'Wrong rollback rejection: {exc}')
    else:
        raise AssertionError('Rollback to blocked version was allowed')
    require(alias(client) == second, 'Rejected rollback changed production')
    record('rollback_to_blocked_rejected', target=blocked)
    old, new = rollback(client, first)
    require((old, new) == (second, first) and alias(client) == first, 'Approved rollback failed')
    # Verify the alias can resolve and load the actual restored toy artifact.
    restored = mlflow.sklearn.load_model(f'models:/{lifecycle.NAME}@production')
    require(restored.predict(pd.DataFrame({'answer': ['alpha']}))[0] == 'correct',
            'Restored model failed a toy prediction')
    record('approved_rollback_and_model_load', old=old, new=new)

    versions = client.search_model_versions(f"name = '{lifecycle.NAME}'")
    evidence['versions'] = [{'version': str(v.version), 'run_id': v.run_id,
                             'quality_gate': v.tags.get('quality_gate'),
                             'release_status': v.tags.get('release_status')} for v in versions]
    evidence['production_alias_after_rollback'] = alias(client)
    evidence['limitations'] = ('Toy data only; no real release eligibility, no API restart or production smoke test. '
                               'production.json is a last-publish record, not updated by rollback.')
    evidence['status'] = 'PASS'
    report = root / 'release_integration_result.json'
    report.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
    print('SYNTHETIC RELEASE INTEGRATION: PASS', flush=True)
    print('Evidence:', report, flush=True)


if __name__ == '__main__':
    main()
