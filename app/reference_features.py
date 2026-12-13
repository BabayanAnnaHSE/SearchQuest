import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer


class ReferenceFeatures(BaseEstimator, TransformerMixin):
    """Лексическое сходство ответа с эталоном и его элементами."""

    def fit(self, X, y=None):
        self.vectorizer_ = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
        texts = X['answer'].tolist() + X['reference_answer'].tolist()
        texts += [p.strip() for s in X['required_elements'] for p in s.split(';') if p.strip()]
        self.vectorizer_.fit(texts)
        return self

    def transform(self, X):
        a = self.vectorizer_.transform(X['answer'])
        b = self.vectorizer_.transform(X['reference_answer'])
        similarity = np.asarray(a.multiply(b).sum(axis=1)).ravel()
        rows = []
        for i, (_, row) in enumerate(X.iterrows()):
            answer = row['answer'].lower()
            ref = row['reference_answer'].lower()
            words = set(re.findall(r'\w+', answer))
            target = set(re.findall(r'\w+', ref))
            parts = [p.strip() for p in row['required_elements'].split(';') if p.strip()]
            scores = np.asarray(self.vectorizer_.transform(parts).multiply(a[i]).sum(axis=1)).ravel() if parts else np.array([0.])
            rows.append([similarity[i], len(words & target)/max(1,len(target)), len(words & target)/max(1,len(words)), min(len(words)/max(1,len(target)), 4), scores.mean(), scores.min(), scores.max(), (scores >= .25).mean(), (scores >= .5).mean(), float(bool(re.search(r'\b(не|нет|нельзя|без)\b', answer)))])
        return np.asarray(rows)
