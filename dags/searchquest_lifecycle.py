"""Один DAG, те же команды, что в DVC. Запуск вручную."""
import json
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator

WORKSPACE = '/home/airflow/searchquest'
PYTHON = '/home/airflow/sq-venv/bin/python'


def choose_release():
    report = json.loads((Path(WORKSPACE) / 'runtime/gate.json').read_text(encoding='utf-8'))
    return 'publish' if report['passed'] else 'blocked'


with DAG(dag_id='searchquest_lifecycle', start_date=datetime(2026, 1, 1), schedule=None,
         catchup=False, max_active_runs=1, default_args={'retries': 1, 'retry_delay': timedelta(seconds=15)},
         tags=['searchquest', 'mlops']) as dag:
    def step(name, extra=''):
        return BashOperator(task_id=name, bash_command=f'{PYTHON} -m pipeline.lifecycle {name} {extra}',
                            cwd=WORKSPACE, skip_on_exit_code=None)
    prepare = step('prepare')
    train = step('train')
    evaluate = step('evaluate')
    validate = step('validate', "{% if dag_run.conf.get('strict_gate', false) %}--strict{% endif %}")
    branch = BranchPythonOperator(task_id='release_decision', python_callable=choose_release)
    publish = step('publish')
    blocked = EmptyOperator(task_id='blocked')
    prepare >> train >> evaluate >> validate >> branch >> [publish, blocked]
