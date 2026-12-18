# SearchQuest — учебный тренажёр поисковых добровольцев

Индивидуальный проект по дисциплине «Жизненный цикл моделей ML/LLM», декабрь 2026. **Локальная ML-модель.** Пользователь — начинающий доброволец, который хочет потренироваться отвечать на вопросы по безопасности, навигации и первой помощи/эвакуации. Система классифицирует свободный ответ как `correct`, `partial` или `incorrect`, показывает эталон, источник и условные баллы (2/1/0).

**Статус:** работающий локальный учебный прототип; production-выпуск заблокирован. Не официальный сервис «ЛизаАлерт», не инструмент аттестации, реальных ПСР или медицинских решений. Разметка и медицинский блок требуют экспертной проверки, могли быть составлены на неактуальных методичках.

## Архитектура

```mermaid
flowchart LR
  U[Пользователь] --> UI[Streamlit]
  UI --> API[FastAPI]
  API --> R[MLflow Registry]
  API --> M[ML inference на CPU]
  API --> L[JSONL и метрики]
  D[CSV в Git] --> P[Подготовка и обучение]
  P --> E[Eval]
  E --> G[Quality Gate]
  G --> R
  G -->|PASS| PUB[Production]
  G -->|BLOCKED| B[Отказ в выпуске]
```

DVC фиксирует зависимости и выходы этапов; Airflow оркестрирует отдельный Docker-контур. MLflow хранит параметры, метрики, хеши, артефакты и версии модели. CI проверяет код и сохранённый результат gate, но не публикует модель.

## Данные и качество

30 вопросов (по 10 на направление); train v1 — 360, v2 — 629, v3 — 1500 синтетических ответов (500 на класс). Validation — 90; два eval по 20 случаев (18 валидных, 2 невалидных). Данные и рубрика: `data/README.md`, `eval/README_v2.md`. Исходные памятки в репозиторий не входят. Источники указаны в `data/scenarios.csv`. Новые ответы — синтетические перефразировки и шаблонные комбинации, не реальные ответы добровольцев; возможны смысловые повторы. Eval v1 использован при выборе улучшений и служит регрессией; v2 сформирован после фиксации кандидата, но также синтетический и не подтверждает качество на реальных пользователях.

| Модель | Validation Macro-F1 | Eval v1 Macro-F1 | Eval v2 Macro-F1 |
|---|---:|---:|---:|
| Baseline (TF-IDF + MultinomialNB, финальные данные) | 0.4906 | 0.4387 | 0.6556 |
| Candidate (LogisticRegression + символьные и семантические признаки) | 0.8345 | 0.6205 | 0.8857 |

Gate: на **каждом** eval Macro-F1 ≥ 0.75, все невалидные запросы отклонены, нет `incorrect → correct` на критичных заданиях. Обе версии BLOCKED. Подробности и ошибки — в [паспорте](project_passport.md). Исторические результаты: `artifacts/final_eval/metrics.csv`, `artifacts/final_eval/release_gate.json` и предсказания по наборам.

## Дополнительные эксперименты (17.12.2026)

| Эксперимент | Изменение | Validation Macro-F1 | Accuracy |
|---|---|---:|---:|
| E0 | Основной candidate, MiniLM | 0.834456 | 0.833333 |
| E1 | Признаки неопределённости | 0.823794 | 0.822222 |
| E2 | Семантическое сравнение фрагментов | 0.846188 | 0.844444 |
| E3 | E2 + NLI | 0.845693 | 0.844444 |
| E4 | E2 + 90 LLM-сгенерированных ответов | 0.825200 | 0.822222 |
| E5_03 | E2, C=5, веса численных блоков 0.25 | 0.846188 | 0.844444 |

E5: 13 конфигураций, шесть достигли одинакового максимума; E5_03 выбран до итогового eval по равной метрике и более сильной регуляризации. E4: 1590 ответов (530 на класс), исходный train неизменён. Экспертной проверки новых примеров не было; NLI-фильтрация E4 не реализована. NLI в E3 — `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`, ревизия `0a71e92a985b6e1ad1828cf67ce9c459639c1dca`, safetensors, CPU; прироста общей метрики не получено. E1–E5 — отдельные исследовательские скрипты, не замена автоматизированного кандидата E0.

| Набор | E0 Macro-F1 | E5_03 Macro-F1 | E5_03 Accuracy | E5_03 gate |
|---|---:|---:|---:|---|
| Eval v1 (18 + 2 invalid) | 0.620491 | 0.620491 | 0.666667 | BLOCKED |
| Eval v2 (18 + 2 invalid) | 0.885714 | 0.822222 | 0.833333 | PASS |
| Eval v3 (90 + 10 invalid) | не оценивался | 0.555556 | 0.655556 | BLOCKED |

E5_03 отклонил 14/14 invalid, критических `incorrect → correct` по определению gate — 0 на всех трёх наборах. Итоговый экспериментальный gate BLOCKED. Прирост на validation не переносится на контрольные наборы. E0 остаётся в demo (Docker Registry v2), E5 не зарегистрирован как production и не интегрирован в основной DVC/Airflow. Порог не изменён. Eval v1/v2 после анализа ошибок — регрессионные проверки; v3 зафиксирован до оценки (коммит `9e22cb1`), синтетическая стресс-выборка, без независимой экспертной разметки, не репрезентативна для реальных добровольцев. Не использовать её для подбора следующей модели без новой контрольной выборки.

Артефакты: `artifacts/embedding_v2_e*_metrics.csv`, отчёты и предсказания E1–E5, `artifacts/e5_final_eval/metrics.csv`, `artifacts/e5_final_eval/decision.json`, `eval/README_v3.md`. Исторический run E5_03: `74e230b4d764428d9b5ebbf34e76ab99` (локальная база автора, не доступен автоматически после клонирования).

## Требования и установка (Windows PowerShell)

Git, Python 3.11 (проверено на 3.11.9), Docker Desktop с Linux containers и Compose, Интернет при первой установке/скачивании весов, несколько ГБ свободного диска. GPU и платный API не нужны. Проверка проводилась на ноутбуке с доступными Docker примерно 6.6 GiB RAM; это не измеренный минимум. При дефиците ресурсов запускать компоненты последовательно.

```powershell
git clone https://github.com/BabayanAnnaHSE/SearchQuest.git
cd SearchQuest
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-embeddings.txt
python -m pip check
Copy-Item .env.example .env
```

Репозиторий публичный и доступен для клонирования без авторизации. Данные уже в Git, DVC remote для их получения не требуется. Веса `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` скачиваются автоматически при первом inference/обучении, версия закреплена в `app/embedding_features.py` (`REVISION`); формат safetensors, CPU. Не менять ревизию без новой проверки качества. `.env` не коммитить.

## 1. Воспроизведение DVC и локального MLflow (отдельный контур)

В первом терминале с активным venv:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

Во втором терминале (активировать venv аналогично):

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
dvc dag
dvc repro --force
Get-Content runtime/gate.json
Test-Path runtime/production.json
dvc repro
```

На свежем клоне `--force` создаёт новые runs в новой базе. При текущих данных `validate --strict` ожидаемо завершится кодом 1 после записи gate и регистрации; `publish` не выполняется. При отсутствии предыдущего выпуска `Test-Path` вернёт False. Повторный запуск в той же базе пропускает неизменённые стадии и не дублирует версии для тех же runs. MLflow UI: `http://127.0.0.1:5000`. Если `--force` не нужен, обычный `dvc repro` использует предыдущие результаты. При удалении базы/артефактов повторить с `--force`.

### Проверенный альтернативный запуск в чистом клоне

В новом venv и отдельной папке, без запуска дополнительного сервера:

```powershell
$env:MLFLOW_TRACKING_URI = 'sqlite:///mlflow_repro.db'
python -m pytest tests/ -q
dvc repro
dvc repro
```

17.12.2026 выполнено чистое клонирование `main` на коммите `1c157fb` в отдельную папку, новое venv Python 3.11.9, установка `requirements-embeddings.txt`, импорт библиотек (torch 2.5.1+cpu, MLflow 2.17.2), pytest: **9 passed, 1 warning, 3.79 s**. Данные и все три eval получены из Git. В отдельной SQLite-базе `mlflow_repro.db` выполнен `dvc repro`: baseline validation F1 0.490610, candidate 0.834456; baseline eval v1/v2 0.438672/0.655556, candidate 0.620491/0.885714. Метрики совпали с исходными до шести знаков. Strict validate вернул 1 из-за BLOCKED, publish не выполнен. Повторный запуск пропустил prepare/train/evaluate, повторил validate, в Registry осталось две версии (baseline=1, candidate=2), без production. Run ID воспроизведения: baseline `eb2e290bb6ae43348eba88e3296f75a1`, candidate `3f523672cad34434be2f5ddedcfd425c`. Использован существующий пользовательский кэш Hugging Face; загрузка весов с нуля, повтор всех E1–E5 и полный Docker/Airflow/UI запуск из чистого клона не проверялись. Различия хешей при клонировании возможны из-за LF/CRLF; DVC пересчитал зависимости. Из проверочной копии lock и локальные базы не отправлялись в Git.

### Повтор исследовательских экспериментов (отдельно от DVC)

В активном venv установить зависимости, выбрать отдельную базу MLflow, затем:

```powershell
$env:MLFLOW_TRACKING_URI = 'sqlite:///mlflow_experiments.db'
python -m pipeline.train_embedding_v2
python -m pipeline.train_embedding_e2
python -m pipeline.train_embedding_e3
python -m pipeline.train_embedding_e4
python -m pipeline.train_embedding_e5
```

Для оценки взять новый run ID строки `embedding_v2_e5_03` из `artifacts/embedding_v2_e5_metrics.csv`:

```powershell
$run = (Import-Csv artifacts/embedding_v2_e5_metrics.csv | Where-Object { $_.model -eq 'embedding_v2_e5_03' }).run_id
python -m pipeline.evaluate_e5 --run-id $run
```

Ожидаемый результат исторического эксперимента — BLOCKED (код 1); скрипт не публикует модель. Команды исследовательской серии проверены в основном окружении, не повторены целиком в чистом клоне.

## 2. Airflow и контейнерный MLflow

Это отдельная база (порт 5001), не копия локальной истории. Исходники должны находиться в локальной ветке `main` и быть закоммичены: Airflow клонирует локальный Git из `/source`.

```powershell
docker compose -f compose.airflow.yaml config --quiet
docker compose -f compose.airflow.yaml build tracking
docker compose -f compose.airflow.yaml up -d
docker compose -f compose.airflow.yaml ps
```

Airflow: `http://127.0.0.1:8080`, пользователь `admin`. Пароль получить локально (не публиковать):

```powershell
docker compose -f compose.airflow.yaml exec airflow cat /opt/airflow/standalone_admin_password.txt
```

Активировать `searchquest_lifecycle`, нажать Trigger DAG, открыть Graph. Ожидается `prepare → train → evaluate → validate → release_decision → blocked`; `publish` skipped. Проверить вкладки Experiments и Models в `http://127.0.0.1:5001`. При первом чистом запуске в Registry ожидаются baseline v1 и candidate v2; при последующих запусках номера могут отличаться. Для строгого сценария доступна конфигурация запуска `{"strict_gate": true}` (отдельный сценарий, не подтверждён фактическим запуском в текущей истории). SQLite и SequentialExecutor используются только для локального обучения.

## 3. FastAPI в Docker и smoke-test

После успешного выполнения DAG, зарегистрировавшего модели:

```powershell
$env:SQ_MODE = 'demo'
Remove-Item Env:SQ_DEMO_VERSION -ErrorAction SilentlyContinue
docker compose -f compose.airflow.yaml -f compose.api.yaml config --quiet
docker compose -f compose.airflow.yaml -f compose.api.yaml build api
docker compose -f compose.airflow.yaml -f compose.api.yaml up -d --wait api
python scripts/smoke_api.py --mode demo
```

`--wait` ожидает готовности контейнера и предотвращает преждевременный smoke-test. При отсутствии поддержки этой опции проверить `ps`, убедиться в `healthy` и запустить smoke отдельно. API: `http://127.0.0.1:8000/docs`. Образ `searchquest-api:0.2.0` основан на `searchquest-airflow:2.10.5`. Настройки: `SQ_MODE` (по умолчанию production), `SQ_DEMO_VERSION` (необязательная конкретная версия), `MLFLOW_TRACKING_URI`. В production необходим алиас production с PASS; в demo явно разрешена предварительная оценка кандидата.

| Маршрут | Назначение |
|---|---|
| GET /health | Доступность процесса, признак загрузки модели |
| GET /version, /model-info | Версия, run ID, режим, gate |
| GET /scenarios | Вопросы и категории |
| POST /predict | Оценка ответа и учебное пояснение |
| GET /metrics | Метрики текущего процесса |

Пример запроса в Swagger: `{"scenario_id":"GEN01","answer":"Проверю заряд рации"}`. Ответ содержит prediction, provisional, model_version, mode, quality_gate, reference_answer, explanation, source, source_section, disclaimer, request_id. Пустой ответ — 422, неизвестное задание — 404, недоступная модель — 503. Проверка схемы не оценивает безопасность произвольного текста.

## 4. Игровой интерфейс

В активном venv при работающем API:

```powershell
$env:SQ_API_URL = 'http://127.0.0.1:8000'
python -m streamlit run frontend/game.py --server.address 127.0.0.1 --server.port 8501
```

Открыть `http://127.0.0.1:8501`. При первом запросе Streamlit о почте нажать Enter. Выбрать направление, отвечать своими словами, сравнивать ответ с эталоном и источником. Ответы пользователя хранятся в текущей игровой сессии, не в обучающем датасете или серверном журнале. Оценка предварительная.

## 5. Тесты, CI и мониторинг

```powershell
python -m pytest tests -v
python -m pipeline.check_saved_gate --expect BLOCKED
```

Лёгкое CI-окружение: `python -m pip install -r requirements-ci.txt` (в отдельном venv). Workflow `.github/workflows/ci.yml` запускается на push, pull_request и вручную; использует тестовые адаптеры и сохранённые результаты, без скачивания тяжёлой модели. Строгий `python -m pipeline.check_saved_gate` возвращает ненулевой код при BLOCKED; CI записывает этот результат, не выполняя deployment.

```powershell
docker compose -f compose.airflow.yaml -f compose.api.yaml exec api tail -n 5 /home/airflow/searchquest/logs/requests.jsonl
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

Для локального API журнал `logs/requests.jsonl`. Метрики сбрасываются при перезапуске процесса; JSONL сохраняется в томе контейнера. После минимум 5 predict-запросов alert при доле 5xx >5% или средней задержке >2000 мс. Это простые учебные пороги; при холодном старте возможна высокая задержка, измерять отдельно тёплые запросы. Для мониторинга качества собирать добровольные обезличенные примеры с экспертной разметкой отдельно от логов, повторять eval; не считать отсутствие 5xx доказательством качества.

## 6. Версии и откат

В демонстрации на существующем реестре с версиями 1 и 2 подтверждено переключение 2 → 1 → 2. Для нового реестра уточнить номера в Models.

```powershell
$env:SQ_DEMO_VERSION = '1'
docker compose -f compose.airflow.yaml -f compose.api.yaml up -d --force-recreate --wait api
python scripts/smoke_api.py --mode demo --version 1
$env:SQ_DEMO_VERSION = '2'
docker compose -f compose.airflow.yaml -f compose.api.yaml up -d --force-recreate --wait api
python scripts/smoke_api.py --mode demo --version 2
```

Production: только после фактического PASS pipeline назначает алиас. При деградации установить `MLFLOW_TRACKING_URI` на нужный реестр, выполнить `python -m pipeline.rollback --version <previous_version>` (заменить placeholder на номер ранее выпущенной PASS-версии), перезапустить API с `SQ_MODE=production`, повторить smoke с `--mode production`. Сейчас такой откат невозможен: ни одной production-версии нет. Проверены demo-переключение, отказ production-отката и тесты с имитацией реестра. Не назначать production вручную в обход gate.

### Интеграционная проверка выпуска и отката (17.12.2026)

В проверочной копии проекта выполнена команда:

```powershell
python -m pipeline.release_integration_demo
```

Скрипт использует отдельную временную папку, SQLite и настоящий MLflow Registry, обучает небольшие классификаторы на искусственных данных и применяет штатные `validate`, `publish` и `rollback`. Порог 0,75 не изменён. Итог терминала: **SYNTHETIC RELEASE INTEGRATION: PASS**.

| Проверка | Фактический результат |
|---|---|
| Неподходящий кандидат v2 | Macro-F1 0,166667 на обоих тестовых наборах; BLOCKED, не опубликован |
| Первый выпуск v3 | Macro-F1 1,0 на обоих искусственных наборах; PASS, алиас production → 3 |
| Второй выпуск v4 | Macro-F1 1,0; PASS, алиас production → 4, предыдущая версия 3 |
| Повторный выпуск | Четыре версии, без дублирования, предыдущая версия сохранена |
| Запрещённый откат | v4 → v2 отклонён |
| Разрешённый откат | v4 → v3; модель загружена через алиас и выполнила тестовый прогноз |

Отчёт запуска: `artifacts/release_integration_result.json` (копируется из пути Evidence, напечатанного скриптом). Исправление обработки отсутствующего production-алиаса позволяет выполнить первый выпуск в MLflow 2.17.2. Тест выполнен в проверочной копии с этим исправлением. Предупреждения об отсутствии сигнатуры относятся к тестовым моделям.

Это проверка механизма, а не качества SearchQuest. Реальные модели остаются BLOCKED, основной Registry и действующий demo API не изменялись. Перезапуск production API и smoke после отката не проверялись. `production.json` отражает последний выпуск, а не текущий алиас после rollback; актуальную версию следует проверять в Registry. Изменение lifecycle.py меняет code_hash и зависимости DVC: результаты чистого клонирования относятся к прежнему коммиту 1c157fb, повторный полный pipeline после исправления не подтверждён.

## Диагностика и остановка

- Ошибка Git в Airflow: в `infra/Dockerfile.airflow` установлен git, в Compose разрешены только `/source` и `/source/.git` как safe.directory. Проверить логи `docker compose -f compose.airflow.yaml logs --tail=80 airflow`.
- `503 model_unavailable`: проверить URI MLflow, алиас, режим, хеш банка; проверка API учитывает LF/CRLF. Не отключать контроль версий.
- `RemoteDisconnected` сразу после recreate: убедиться, что контейнер healthy. `docker compose -f compose.airflow.yaml -f compose.api.yaml logs --tail=80 api`.
- Ошибки DVC/MLflow при импорте: закреплены pathspec 0.12.1 и SQLAlchemy 2.0.36. Выполнить `pip check`.
- Streamlit connection refused: проверить терминал, завершить первоначальный запрос email, проверить порт 8501.
- Остановить Streamlit и локальный MLflow через Ctrl+C. Docker: `docker compose -f compose.airflow.yaml -f compose.api.yaml stop`. Не использовать `down -v`, не удалять локальные `mlflow.db`, `mlartifacts/` и Docker volumes, если нужна история.

## Ограничения и статус проверки

Отдельные компоненты и интеграция проверены 12–17 декабря 2026 на компьютере автора; **основной DVC pipeline воспроизведён после чистого клонирования**, полный запуск Docker/Airflow/UI из чистого клона не подтверждён. После объединения экспериментов на `main` (1c157fb) — 9 тестов и smoke demo успешно, 0 серверных ошибок; CI №12 на коммите `f13737c` — Success, 22 с, release gate failure (ожидаемая блокировка). CI после последнего исправления нужно проверить отдельно. Промышленного выпуска, реального production-отката, экспертной оценки медицинских заданий и измеренного качества на реальных добровольцах пока нет. Сервис не требует платного API; CPU, память, диск и электричество остаются ресурсными затратами. Перед внешней публикацией согласовать право использования материалов и экспертную проверку. Не хранить секреты или персональные данные в репозитории и скриншотах.
