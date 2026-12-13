from pathlib import Path
import hashlib
import subprocess
import platform
import os

import joblib
import pandas as pd
import yaml
import mlflow
import mlflow.sklearn
import sklearn

from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# Корневая папка проекта
ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

# Загружаем параметры проекта
with open(ROOT / "params.yaml", encoding="utf-8") as file:
    params = yaml.safe_load(file)


# Загружаем данные
train_path = ROOT / params["data"]["train_path"]
validation_path = ROOT / params["data"]["validation_path"]
scenarios_path = ROOT / params["data"]["scenarios_path"]
eval_path = ROOT / params["data"]["eval_path"]

train = pd.read_csv(train_path)
validation = pd.read_csv(validation_path)
scenarios = pd.read_csv(scenarios_path)


# Настраиваем подключение к MLflow
mlflow.set_tracking_uri(
    os.getenv(
        "MLFLOW_TRACKING_URI",
        params["mlflow"]["tracking_uri"]
    )
)

mlflow.set_experiment(
    params["mlflow"]["experiment_name"]
)


def get_file_hash(path):
    """Получаем контрольную сумму файла."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def get_git_commit():
    """Получаем идентификатор текущего Git-коммита."""

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True
    ).strip()


def prepare_features(data):
    """Объединяем вопрос и ответ пользователя."""

    data = data.merge(
        scenarios[["scenario_id", "question"]],
        on="scenario_id",
        how="left",
        validate="many_to_one"
    )

    if data["question"].isna().any():
        raise ValueError("Неизвестный идентификатор задания")

    return data["question"] + " [SEP] " + data["answer"]


# Формируем признаки
X_train = prepare_features(train)
y_train = train["label"]

X_val = prepare_features(validation)
y_val = validation["label"]

random_state = params["project"]["random_state"]

labels = ["correct", "partial", "incorrect"]


# Модель 1. Baseline
baseline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=tuple(
            params["baseline"]["ngram_range"]
        )
    )),
    ("classifier", MultinomialNB(
        alpha=params["baseline"]["alpha"]
    ))
])


# Модель 2. Словесные N-граммы
candidate = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=tuple(
            params["candidate"]["ngram_range"]
        )
    )),
    ("classifier", LogisticRegression(
        C=params["candidate"]["C"],
        max_iter=params["candidate"]["max_iter"],
        random_state=random_state
    ))
])


# Модель 3. Символьные N-граммы
char_candidate = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer=params["char_candidate"]["analyzer"],
        ngram_range=tuple(
            params["char_candidate"]["ngram_range"]
        )
    )),
    ("classifier", LogisticRegression(
        C=params["char_candidate"]["C"],
        max_iter=params["char_candidate"]["max_iter"],
        random_state=random_state
    ))
])


# Модель 4. Объединение двух типов признаков
combined_candidate = Pipeline([
    ("features", FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            ngram_range=tuple(
                params["combined_candidate"]["word_ngram_range"]
            )
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(
                params["combined_candidate"]["char_ngram_range"]
            )
        ))
    ])),
    ("classifier", LogisticRegression(
        C=params["combined_candidate"]["C"],
        max_iter=params["combined_candidate"]["max_iter"],
        random_state=random_state
    ))
])


# Создаём папки для результатов
models_dir = ROOT / "models"
artifacts_dir = ROOT / "artifacts"

models_dir.mkdir(exist_ok=True)
artifacts_dir.mkdir(exist_ok=True)


def train_and_evaluate(model, model_name):
    """Обучаем модель и сохраняем эксперимент в MLflow."""

    with mlflow.start_run(run_name=model_name) as run:

        # Сохраняем параметры эксперимента
        mlflow.log_params(params[model_name])

        mlflow.log_params({
            "train_size": len(train),
            "validation_size": len(validation),
            "random_state": random_state,
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__
        })

        # Фиксируем происхождение результата
        mlflow.set_tags({
            "git_commit": get_git_commit(),
            "train_hash": get_file_hash(train_path),
            "validation_hash": get_file_hash(validation_path),
            "scenarios_hash": get_file_hash(scenarios_path),
            "eval_hash": get_file_hash(eval_path),
            "training_code_hash": get_file_hash(Path(__file__)),
            "features_version": model_name,
            "dataset_version": "v3"
        })

        # Обучаем модель
        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        # Рассчитываем метрики
        accuracy = accuracy_score(y_val, predictions)

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        report = classification_report(
            y_val,
            predictions,
            output_dict=True,
            zero_division=0
        )

        # Записываем метрики в MLflow
        mlflow.log_metrics({
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

        for label in labels:
            mlflow.log_metric(
                f"f1_{label}",
                report[label]["f1-score"]
            )

        # Сохраняем матрицу ошибок
        matrix = confusion_matrix(
            y_val,
            predictions,
            labels=labels
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=labels,
            columns=labels
        )

        matrix_path = (
            artifacts_dir / f"{model_name}_confusion_matrix.csv"
        )

        matrix_df.to_csv(matrix_path)

        mlflow.log_artifact(str(matrix_path))

        # Сохраняем предсказания для анализа ошибок
        predictions_df = validation.copy()

        predictions_df["prediction"] = predictions

        predictions_df["is_correct"] = (
            predictions_df["label"]
            == predictions_df["prediction"]
        )

        predictions_path = (
            artifacts_dir / f"{model_name}_predictions.csv"
        )

        predictions_df.to_csv(
            predictions_path,
            index=False
        )

        mlflow.log_artifact(str(predictions_path))

        # Сохраняем отчёт по классам
        report_path = (
            artifacts_dir / f"{model_name}_report.csv"
        )

        pd.DataFrame(report).transpose().to_csv(report_path)

        mlflow.log_artifact(str(report_path))

        # Сохраняем конфигурацию проекта
        mlflow.log_artifact(str(ROOT / "params.yaml"))
        mlflow.log_artifact(str(ROOT / "requirements.txt"))

        # Сохраняем обученную модель локально
        joblib.dump(
            model,
            models_dir / f"{model_name}.joblib"
        )

        # Сохраняем модель в MLflow
        # Явно описываем формат входных и выходных данных модели
        input_example = X_train.iloc[:2].to_numpy(dtype=str)

        signature = infer_signature(
            input_example,
            model.predict(input_example)
        )

        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            input_example=input_example,
            signature=signature
        )

        print(f"\n{'=' * 50}")
        print(f"Модель: {model_name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")
        print(f"MLflow run ID: {run.info.run_id}")

        return {
            "model": model_name,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "run_id": run.info.run_id
        }


# Запускаем эксперименты
results = [
    train_and_evaluate(baseline, "baseline"),
    train_and_evaluate(candidate, "candidate"),
    train_and_evaluate(char_candidate, "char_candidate"),
    train_and_evaluate(combined_candidate, "combined_candidate")
]

# Сравниваем модели
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "macro_f1",
    ascending=False
)

results_df.to_csv(
    artifacts_dir / "validation_metrics.csv",
    index=False
)

print("\nСравнение моделей:")
print(results_df.to_string(index=False))