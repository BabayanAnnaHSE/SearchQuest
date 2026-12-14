"""Семантические признаки на основе фиксированного энкодера."""
from functools import lru_cache
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

MODEL_ID = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
REVISION = '86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d'


@lru_cache(maxsize=1)
def encoder():
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    return SentenceTransformer(MODEL_ID, revision=REVISION, device='cpu', model_kwargs={'use_safetensors': True})


# Кэш только в памяти процесса, веса не входят в joblib.
_cache = {}


def vectors(texts):
    texts = list(dict.fromkeys(texts))
    missing = [t for t in texts if t not in _cache]
    if missing:
        arr = encoder().encode(missing, batch_size=32, normalize_embeddings=True, show_progress_bar=len(missing)>100)
        _cache.update(zip(missing, arr))
    return {t: _cache[t] for t in texts}


class EmbeddingFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        answers = X['answer'].tolist()
        refs = X['reference_answer'].tolist()
        parts = [[p.strip() for p in s.split(';') if p.strip()] for s in X['required_elements']]
        v = vectors(answers + refs + [p for group in parts for p in group])
        rows = []
        for a, r, group in zip(answers, refs, parts):
            av, rv = v[a], v[r]
            scores = np.array([av @ v[p] for p in group] or [0.])
            rows.append([av @ rv, scores.mean(), scores.min(), scores.max(), (scores >= .5).mean(), (scores >= .7).mean()])
        return np.asarray(rows)
