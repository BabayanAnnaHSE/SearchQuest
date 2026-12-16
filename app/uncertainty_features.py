"""Дополнительные признаки неопределённости ответа."""

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class UncertaintyFeatures(BaseEstimator, TransformerMixin):

    PATTERNS = [
        r'\bне знаю\b',
        r'\bне помню\b',
        r'\bне уверен[а]?\b',
        r'\bне могу сказать\b',
        r'\bне могу вспомнить\b',
        r'\bне разобрал[асься]*\b',
        r'\bне подскажу\b',
        r'\bзатрудняюсь\b',
        r'\bзабыл[а]?\b',
        r'\bкажется\b',
        r'\bвозможно\b',
        r'\bнаверное\b',
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []

        for answer in X['answer']:
            text = str(answer).lower().replace('ё', 'е')

            # Количество признаков неопределённости
            matches = sum(
                len(re.findall(pattern, text))
                for pattern in self.PATTERNS
            )

            # Наличие противопоставления
            contrast = bool(
                re.search(r'\b(но|однако|хотя|зато)\b', text)
            )

            # Признание отсутствия знаний
            uncertainty = bool(matches)

            # Неопределённость в сочетании
            # с противопоставлением
            partial_signal = uncertainty and contrast

            # Длина ответа
            word_count = len(re.findall(r'\w+', text))

            rows.append([
                float(uncertainty),
                float(matches),
                float(contrast),
                float(partial_signal),
                float(word_count),
            ])

        return np.asarray(rows, dtype=float)