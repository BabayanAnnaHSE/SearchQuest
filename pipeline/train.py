from pathlib import Path

import joblib
import pandas as pd
import yaml

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report


# Определяем корневую папку проекта
ROOT = Path(__file__).resolve().parents[1]

# Загружаем параметры экспериментов
with open(ROOT / "params.yaml", encoding="utf-8") as file:
    params = yaml.safe_load(file)

# Загружаем обучающую и валидационную выборки
train = pd.read_csv(ROOT / params["data"]["train_path"])
validation = pd.read_csv(ROOT / params["data"]["validation_path"])

scenarios = pd.read_csv(ROOT / params["data"]["scenarios_path"])


def prepare_features(data):
    """Объединяем вопрос и ответ пользователя."""

    data = data.merge(
        scenarios[["scenario_id", "question"]],
        on="scenario_id",
        how="left",
        validate="many_to_one"
    )

    if data["question"].isna().any():
        raise ValueError("Обнаружен неизвестный идентификатор задания")

    return data["question"] + " [SEP] " + data["answer"]


# Формируем признаки и целевые переменные
X_train = prepare_features(train)
y_train = train["label"]

X_val = prepare_features(validation)
y_val = validation["label"]

# Фиксируем random_state для воспроизводимости
random_state = params["project"]["random_state"]

# Базовая модель
baseline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=tuple(params["baseline"]["ngram_range"])
    )),
    ("classifier", MultinomialNB(
        alpha=params["baseline"]["alpha"]
    ))
])

# Модель-кандидат
candidate = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=tuple(params["candidate"]["ngram_range"])
    )),
    ("classifier", LogisticRegression(
        C=params["candidate"]["C"],
        max_iter=params["candidate"]["max_iter"],
        random_state=random_state
    ))
])

# Создаём папку для сохранения моделей
models_dir = ROOT / "models"
models_dir.mkdir(exist_ok=True)


def train_and_evaluate(model, model_name):
    """Обучаем модель, рассчитываем метрики и сохраняем результат."""

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    print(f"\n{'=' * 50}")
    print(f"Модель: {model_name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")

    print("\nОтчёт по классам:")
    print(classification_report(
        y_val,
        predictions,
        zero_division=0
    ))

    # Сохраняем обученную модель вместе с векторизатором
    model_path = models_dir / f"{model_name}.joblib"
    joblib.dump(model, model_path)

    return {
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


# Запускаем два эксперимента
results = [
    train_and_evaluate(baseline, "baseline"),
    train_and_evaluate(candidate, "candidate")
]

# Формируем сравнительную таблицу
results_df = pd.DataFrame(results)

print("\nСравнение моделей:")
print(results_df.to_string(index=False))

# Сохраняем результаты экспериментов
artifacts_dir = ROOT / "artifacts"
artifacts_dir.mkdir(exist_ok=True)

results_df.to_csv(
    artifacts_dir / "validation_metrics.csv",
    index=False
)