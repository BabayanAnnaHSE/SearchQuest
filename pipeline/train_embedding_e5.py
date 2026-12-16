"""Эксперименты с эмбеддингами. Запуск: python -m pipeline.train_embedding_e5."""
import hashlib
import os
import platform
import subprocess
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
import yaml
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.reference_features import ReferenceFeatures
from app.fragment_features import FragmentFeatures
from app.embedding_features import EmbeddingFeatures, MODEL_ID, REVISION
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ['text', 'answer', 'reference_answer', 'required_elements']
LABELS = ['correct', 'partial', 'incorrect']


def main():
    load_dotenv(ROOT / '.env')
    params = yaml.safe_load((ROOT / 'params.yaml').read_text(encoding='utf-8'))
    paths = {k: ROOT / params['data'][k] for k in ['train_path', 'validation_path', 'scenarios_path', 'eval_path']}
    scenarios = pd.read_csv(paths['scenarios_path'])
    train = pd.read_csv(paths['train_path']).merge(scenarios, on='scenario_id', validate='many_to_one', how='left')
    val = pd.read_csv(paths['validation_path']).merge(scenarios, on='scenario_id', validate='many_to_one', how='left')
    for frame in [train, val]:
        frame['text'] = frame['question'] + ' [SEP] ' + frame['answer']
        if frame[COLUMNS].isna().any().any():
            raise ValueError('Пропуски в признаках или неизвестный вопрос')
    X, y = train[COLUMNS], train['label']
    X_val, y_val = val[COLUMNS], val['label']
    seed = params['project']['random_state']
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', params['mlflow']['tracking_uri']))
    mlflow.set_experiment(params['mlflow']['experiment_name'])
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    hashes = {k.replace('_path', '_hash'): hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    source_files = [Path(__file__), ROOT / 'app' / 'fragment_features.py', ROOT / 'app' / 'reference_features.py', ROOT / 'app' / 'embedding_features.py']
    code_hash = hashlib.sha256(b''.join(f.read_bytes() for f in source_files)).hexdigest()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())
    for folder in ['models', 'artifacts']:
        (ROOT / folder).mkdir(exist_ok=True)
    results = []
    # Ограниченный заранее заданный поиск, включая контрольную конфигурацию E2.
    configs = [(c, .25, .25, .25) for c in [.1, 1, 5, 10, 20, 50]]
    configs += [(10, r, s, f) for r, s, f in [(.5,.25,.25), (1,.25,.25), (.25,.5,.25), (.25,1,.25), (.25,.25,.5), (.25,.25,1), (.5,.5,.5)]]
    for i, (c, ref_weight, semantic_weight, fragment_weight) in enumerate(configs, 1):
        name = f'embedding_v2_e5_{i:02d}' 
        features = ColumnTransformer([
            ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)), 'text'),
            ('ref', Pipeline([('similarity', ReferenceFeatures()), ('scale', StandardScaler())]),
             ['answer', 'reference_answer', 'required_elements']),
            ('semantic', Pipeline([('embedding', EmbeddingFeatures()), ('scale', StandardScaler())]),
             ['answer', 'reference_answer', 'required_elements']),
            ('fragment', Pipeline([('features', FragmentFeatures()), ('scale', StandardScaler())]), ['answer', 'required_elements'])
        ], transformer_weights={'ref': ref_weight, 'semantic': semantic_weight, 'fragment': fragment_weight})
        model = Pipeline([('features', features), ('classifier', LogisticRegression(C=c, max_iter=1000, random_state=seed))])
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({'fragment_features': True, 'fragment_weight': fragment_weight, 'experiment_stage': 'E5'})
            mlflow.log_artifact(str(ROOT / 'app' / 'fragment_features.py'))
            mlflow.log_params({'C': c, 'embedding_model': MODEL_ID, 'embedding_revision': REVISION, 'semantic_weight': semantic_weight, 'torch_version': version('torch'), 'transformers_version': version('transformers'), 'sentence_transformers_version': version('sentence-transformers'), 'max_iter': 1000, 'reference_weight': ref_weight, 'char_ngram_range': '3-5', 'similarity_ngram_range': '2-4', 'random_state': seed, 'train_size': len(train), 'validation_size': len(val), 'python_version': platform.python_version(), 'sklearn_version': sklearn.__version__})
            mlflow.set_tags({'git_commit': commit, 'git_dirty': str(dirty).lower(), 'experiment_code_hash': code_hash, 'dataset_version': 'v3', 'features_version': 'embedding_v2_e5', **hashes})
            model.fit(X, y)
            pred = model.predict(X_val)
            metrics = {'accuracy': accuracy_score(y_val, pred), 'macro_f1': f1_score(y_val, pred, labels=LABELS, average='macro', zero_division=0)}
            mlflow.log_metrics(metrics)
            report = classification_report(y_val, pred, labels=LABELS, output_dict=True, zero_division=0)
            for label in LABELS:
                mlflow.log_metric('f1_' + label, report[label]['f1-score'])
            output = val[['id', 'scenario_id', 'answer', 'label']].copy()
            output['prediction'] = pred
            output['is_correct'] = output['label'] == output['prediction']
            paths_out = [ROOT / 'artifacts' / f'{name}_{suffix}.csv' for suffix in ['predictions', 'confusion_matrix', 'report']]
            output.to_csv(paths_out[0], index=False)
            pd.DataFrame(confusion_matrix(y_val, pred, labels=LABELS), index=LABELS, columns=LABELS).to_csv(paths_out[1])
            pd.DataFrame(report).T.to_csv(paths_out[2])
            for path in paths_out + [ROOT / 'params.yaml', ROOT / 'requirements.txt', Path(__file__), ROOT / 'app' / 'reference_features.py', ROOT / 'app' / 'embedding_features.py', ROOT / 'requirements-embeddings.txt']:
                mlflow.log_artifact(str(path))
            # Сохраняем модель только при улучшении текущего лучшего результата.
            if not results or metrics['macro_f1'] > max(r['macro_f1'] for r in results):
                joblib.dump(model, ROOT / 'models' / f'{name}.joblib')
                example = X.iloc[:2].copy()
                mlflow.sklearn.log_model(model, artifact_path='model', input_example=example, signature=infer_signature(example, model.predict(example)), code_paths=[str(ROOT / 'app')], pip_requirements=['scikit-learn=='+sklearn.__version__, 'numpy=='+version('numpy'), 'pandas=='+pd.__version__, 'torch=='+version('torch').split('+')[0], 'sentence-transformers=='+version('sentence-transformers'), 'transformers=='+version('transformers'), 'huggingface-hub=='+version('huggingface-hub'), 'mlflow=='+mlflow.__version__])
            results.append({'model': name, 'C': c, 'reference_weight': ref_weight, 'semantic_weight': semantic_weight, 'fragment_weight': fragment_weight, **metrics, 'run_id': run.info.run_id})
            print(f'[{i}/{len(configs)}]', name, metrics, run.info.run_id, flush=True)
    result = pd.DataFrame(results).sort_values('macro_f1', ascending=False, kind='stable')
    result.to_csv(ROOT / 'artifacts' / 'embedding_v2_e5_metrics.csv', index=False)
    best = result.iloc[0]['model']
    errors = pd.read_csv(ROOT / 'artifacts' / f'{best}_predictions.csv')
    print('\nСравнение моделей:\n', result.to_string(index=False))
    print('\nПримеры ошибок лучшей модели:\n', errors.loc[~errors['is_correct'], ['scenario_id', 'answer', 'label', 'prediction']].head(5).to_string(index=False))


if __name__ == '__main__':
    main()
