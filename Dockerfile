FROM searchquest-airflow:2.10.5
USER airflow
WORKDIR /home/airflow/searchquest
COPY --chown=airflow:root app/ app/
COPY --chown=airflow:root data/scenarios.csv data/scenarios.csv
RUN mkdir -p logs
ENV PYTHONUNBUFFERED=1 HF_HOME=/home/airflow/hf-cache
EXPOSE 8000
ENTRYPOINT ["/home/airflow/sq-venv/bin/python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
