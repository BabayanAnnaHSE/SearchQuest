# SearchQuest: автоматизация жизненного цикла

## DVC (Windows, PowerShell)

Запускать из корня проекта в активном `.venv`; локальный MLflow должен работать на порту 5000. Установлены `requirements-embeddings.txt` и CPU PyTorch. Данные и предыдущие отчёты остаются в Git. Добавить в `.gitignore` `runtime/` и `models/*.joblib`. При желании явно записать в `params.yaml` настройки уже выбранного кандидата:

```yaml
release_candidate:
  C: 10
  similarity_weight: 0.25
  char_ngram_range: [3, 5]
  max_iter: 1000
```

```powershell
dvc dag
dvc repro
Get-Content runtime/gate.json
```

Стадии: `prepare` (проверка и хеши) → `train` (два реальных обучения и MLflow runs) → `evaluate` (два eval-набора для каждой версии) → `validate` (gate + Registry) → `publish` (алиас production и манифест только после PASS). Предыдущие исторические отчёты в `artifacts/` не перезаписываются. При повторном обучении создаются новые runs; повтор регистрации одного run не создаёт дубликат версии. Алиасы baseline/candidate указывают на новые зарегистрированные версии. Production при блокировке не меняется. Старый `runtime/production.json`, если существует, сохраняется.

При BLOCKED команда `dvc repro` завершится с ненулевым кодом на стадии validate, что является ожидаемым результатом контроля качества. При техническом исключении смотреть traceback; это не равнозначно отказу gate. Повторить `dvc repro validate` для проверки регистрации и повторного запуска. Если MLflow DB удалена, выполнить `dvc repro --force` для создания новых runs.

Сохранить `dvc.yaml`, `dvc.lock` и исходники в Git. Runtime и веса не коммитить. Для отчёта сохранить отдельные небольшие копии JSON и скриншоты после фактического запуска; не включать конфиденциальную информацию.

## Airflow (Docker Desktop, Linux containers)

Отдельный учебный контур, не затрагивающий локальную `mlflow.db`: MLflow в Docker доступен на `http://127.0.0.1:5001`, Airflow — `http://127.0.0.1:8080`. Веса загружаются в отдельный Docker volume. Для сборки требуется Интернет и несколько ГБ свободного диска. Все исходники должны быть закоммичены в `main` до запуска: контейнер клонирует локальный Git-репозиторий из read-only bind mount. Никаких GitHub credentials не нужно.

```powershell
docker compose -f compose.airflow.yaml build tracking
docker compose -f compose.airflow.yaml up -d
docker compose -f compose.airflow.yaml ps
docker compose -f compose.airflow.yaml logs --tail 60 airflow
```

Пользователь standalone: `admin`. Пароль берётся из лога запуска или файла:

```powershell
docker compose -f compose.airflow.yaml exec airflow cat /opt/airflow/standalone_admin_password.txt
```

Открыть Airflow, включить DAG `searchquest_lifecycle`, нажать Trigger DAG. По умолчанию блокировка качества фиксируется веткой `blocked`, а `publish` пропускается; DAG технически завершается успешно. Для строгого запуска указать конфигурацию `{"strict_gate": true}` в Trigger DAG w/ config. При непрохождении порога `validate` завершится ошибкой, будет один retry, `publish` не выполняется. Это демонстрация технического прохода и блокировки, не успешного production-релиза. Успешный production-релиз возможен только при фактическом PASS на обоих eval.

При необходимости сохранить отчёт Airflow отдельно:

```powershell
New-Item -ItemType Directory -Force artifacts/airflow_run | Out-Null
docker compose -f compose.airflow.yaml cp airflow:/home/airflow/searchquest/runtime/gate.json artifacts/airflow_run/gate.json
```

Остановка без удаления данных:

```powershell
docker compose -f compose.airflow.yaml stop
```

Не использовать `down -v`, если нужны история Airflow, отдельная MLflow DB и кеш весов. При повторном старте существующий контейнер обновляет рабочую копию из локальной ветки main; не обновлять исходники во время активного DAG. Версия Airflow закреплена, зависимости ML изолированы в отдельном venv внутри образа.
