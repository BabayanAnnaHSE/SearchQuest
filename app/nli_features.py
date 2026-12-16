"""NLI-признаки: вероятности отношений ответа к элементам эталона."""
from functools import lru_cache
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

NLI_MODEL_ID = 'MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli'
NLI_REVISION = '0a71e92a985b6e1ad1828cf67ce9c459639c1dca'


@lru_cache(maxsize=1)
def encoder():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_ID, revision=NLI_REVISION, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        NLI_MODEL_ID, revision=NLI_REVISION, use_safetensors=True, trust_remote_code=False
    ).to('cpu').eval()
    labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
    order = [labels[k] for k in ('entailment', 'neutral', 'contradiction')]
    return tokenizer, model, order


def probabilities(pairs, batch_size=16):
    import torch
    tokenizer, model, order = encoder()
    rows = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        inputs = tokenizer([a for a, _ in batch], [b for _, b in batch],
                           padding=True, truncation=True, max_length=512, return_tensors='pt')
        with torch.inference_mode():
            p = torch.softmax(model(**inputs).logits, dim=-1)[:, order]
        rows.extend(p.cpu().numpy())
        if len(pairs) > 100 and ((start // batch_size + 1) % 25 == 0 or start + batch_size >= len(pairs)):
            print(f'NLI pairs: {min(start + batch_size, len(pairs))}/{len(pairs)}', flush=True)
    return np.asarray(rows, dtype=float)


class NLIFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        groups = []
        for answer, elements, reference in zip(X['answer'], X['required_elements'], X['reference_answer']):
            parts = [p.strip() for p in elements.split(';') if p.strip()] or [reference]
            groups.append([(answer, p) for p in parts] + [(answer, reference)])
        if not groups:
            return np.empty((0, 12))
        pairs = list(dict.fromkeys(pair for group in groups for pair in group))
        lookup = dict(zip(pairs, probabilities(pairs)))
        rows = []
        for group in groups:
            scores = np.asarray([lookup[p] for p in group[:-1]])
            e, n, c = scores.T
            full = lookup[group[-1]]
            rows.append([e.mean(), e.min(), e.max(), n.mean(), c.mean(), c.max(),
                         (e >= .5).mean(), (c >= .5).mean(), (e - c).mean(), *full])
        return np.asarray(rows, dtype=float)
