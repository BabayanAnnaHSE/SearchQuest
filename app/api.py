"""SearchQuest API: локальный учебный inference и безопасные метрики."""
import hashlib
import json
import logging
import os
import threading
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictStr

from app.input_validation import validate_input

ROOT = Path(__file__).resolve().parents[1]
NAME = 'SearchQuestClassifier'
DISCLAIMER = 'Учебный прототип. Оценка модели может быть ошибочной; не использовать для реальных ПСР или медицинских решений.'


class Answer(BaseModel):
    scenario_id: StrictStr = Field(max_length=32)
    answer: StrictStr = Field(max_length=2000)


class Prediction(BaseModel):
    request_id: str
    scenario_id: str
    prediction: str
    provisional: bool
    model_version: str
    mode: str
    quality_gate: str
    reference_answer: str
    explanation: str
    source: str
    source_section: str
    disclaimer: str


class RegistryAdapter:
    def __init__(self):
        import mlflow
        import mlflow.sklearn
        from mlflow.tracking import MlflowClient
        mode = os.getenv('SQ_MODE', 'production')
        if mode not in ('demo', 'production'):
            raise ValueError('Unknown mode')
        uri = os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5001')
        mlflow.set_tracking_uri(uri)
        client = MlflowClient(tracking_uri=uri)
        alias = 'candidate' if mode == 'demo' else 'production'
        selected = os.getenv('SQ_DEMO_VERSION', '').strip()
        if selected and mode != 'demo':
            raise ValueError('SQ_DEMO_VERSION is only allowed in demo mode')
        if selected and not selected.isdecimal():
            raise ValueError('Invalid demo version')
        mv = (client.get_model_version(NAME, selected) if selected else
              client.get_model_version_by_alias(NAME, alias))
        if selected:
            alias = None
        gate = mv.tags.get('quality_gate', 'UNKNOWN')
        if mode == 'production' and gate != 'PASS':
            raise RuntimeError('Model has not passed quality gate')
        run = client.get_run(mv.run_id)
        raw = (ROOT / 'data/scenarios.csv').read_bytes()
        digests = {hashlib.sha256(raw).hexdigest(),
                   hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest(),
                   hashlib.sha256(raw.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')).hexdigest()}
        if run.data.tags.get('scenarios_hash') not in digests:
            raise RuntimeError('Scenario version mismatch')
        self.model = mlflow.sklearn.load_model(f'models:/{NAME}/{mv.version}')
        self.info = {'mode': mode, 'version': str(mv.version), 'run_id': mv.run_id,
                     'quality_gate': gate, 'alias': alias}
        self.reference = run.data.tags.get('features_version') != 'word_v1'
        self.lock = threading.Lock()

    def predict(self, scenario, answer):
        text = scenario['question'] + ' [SEP] ' + answer
        x = pd.DataFrame([{'text': text, 'answer': answer,
                           'reference_answer': scenario['reference_answer'],
                           'required_elements': scenario['required_elements']}]) if self.reference else [text]
        # Не сохраняем пользовательский текст в кеше между запросами.
        from app.embedding_features import _cache
        with self.lock:
            try:
                return str(self.model.predict(x)[0])
            finally:
                _cache.clear()


def create_app(adapter_factory=RegistryAdapter, log_path=None):
    api = FastAPI(title='SearchQuest', version='0.1.0')
    scenarios = pd.read_csv(ROOT / 'data/scenarios.csv', keep_default_na=False).set_index('scenario_id')
    lookup = scenarios.to_dict('index')
    lock = threading.RLock()
    counts = Counter()
    total_ms = 0.0
    slow = 0
    adapter = None
    path = Path(log_path or ROOT / 'logs/requests.jsonl')

    def get_adapter():
        nonlocal adapter
        with lock:
            if adapter is None:
                try:
                    adapter = adapter_factory()
                except Exception as exc:
                    logging.getLogger('searchquest').exception('Model unavailable')
                    raise HTTPException(503, 'model_unavailable') from None
            return adapter

    @api.middleware('http')
    async def record(request: Request, call_next):
        nonlocal total_ms, slow
        rid = uuid4().hex
        request.state.request_id = rid
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse({'detail': 'internal_error'}, status_code=500)
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        response.headers['X-Request-ID'] = rid
        if request.url.path == '/predict':
            event = {'request_id': rid, 'status': response.status_code, 'latency_ms': elapsed,
                     'version': adapter.info['version'] if adapter else None,
                     'mode': adapter.info['mode'] if adapter else None,
                     'input_chars': getattr(request.state, 'input_chars', None),
                     'prediction': getattr(request.state, 'prediction', None),
                     'timestamp': time.time()}
            with lock:
                counts[response.status_code] += 1
                total_ms += elapsed
                slow += int(elapsed > 2000)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(event) + '\n')
        return response

    @api.get('/health')
    def health():
        return {'status': 'ok', 'model_loaded': adapter is not None}

    @api.get('/version')
    @api.get('/model-info')
    def model_info():
        return {**get_adapter().info, 'disclaimer': DISCLAIMER}

    @api.get('/scenarios')
    def list_scenarios():
        return [{'scenario_id': sid, 'category': s['category'], 'question': s['question']} for sid, s in lookup.items()]

    @api.post('/predict', response_model=Prediction)
    def predict(body: Answer, request: Request):
        request.state.input_chars = len(body.answer)
        error = validate_input(body.scenario_id, body.answer, lookup)
        if error:
            raise HTTPException(404 if error == 'unknown_scenario' else 422, error)
        a = get_adapter()
        s = lookup[body.scenario_id]
        label = a.predict(s, body.answer)
        if label not in ('correct', 'partial', 'incorrect'):
            raise HTTPException(503, 'unexpected_prediction')
        request.state.prediction = label
        return {'request_id': request.state.request_id, 'scenario_id': body.scenario_id, 'prediction': label,
                'provisional': True, 'model_version': a.info['version'],
                'mode': a.info['mode'], 'quality_gate': a.info['quality_gate'],
                'reference_answer': s['reference_answer'], 'explanation': s['explanation'],
                'source': s['source'], 'source_section': s['source_section'],
                'disclaimer': DISCLAIMER}

    @api.get('/metrics')
    def metrics():
        with lock:
            n = sum(counts.values())
            failures = sum(v for k, v in counts.items() if k >= 500)
            return {'requests': n, 'status_counts': dict(counts), 'server_errors': failures,
                    'server_error_rate': failures / max(n, 1), 'mean_latency_ms': total_ms / max(n, 1),
                    'slow_requests': slow, 'scope': 'current_process_predict_requests',
                    'alert': n >= 5 and (failures / n > .05 or total_ms / n > 2000)}

    return api


app = create_app()
