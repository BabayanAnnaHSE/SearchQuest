"""Semantic coverage of required elements by individual answer fragments."""
import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from app.embedding_features import vectors


def fragments(answer):
    # Keep negations within the fragment; never drop uncertainty clauses.
    parts = re.split(r'[;!?\n]+|,(?!\d)|(?<!\d)\.(?!\d)|\b(?:но|однако|затем|потом)\b', answer, flags=re.I)
    return list(dict.fromkeys([answer] + [p.strip() for p in parts if p.strip()]))[:24]


class FragmentFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        groups = [fragments(a) for a in X['answer']]
        required = [[p.strip() for p in s.split(';') if p.strip()] for s in X['required_elements']]
        v = vectors([p for group in groups + required for p in group])
        rows = []
        for group, targets in zip(groups, required):
            if not targets:
                rows.append([0.] * 7)
                continue
            scores = np.stack([v[p] for p in group]) @ np.stack([v[p] for p in targets]).T
            best = scores.max(axis=0)
            whole = scores[0]
            rows.append([best.mean(), best.min(), best.max(), (best >= .5).mean(),
                         (best >= .7).mean(), (best - whole).mean(), (best - whole).max()])
        return np.asarray(rows, dtype=float).reshape(-1, 7)
