"""Airflow uses its own interpreter. ML steps run in the project's .venv."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator

ROOT = Path(__file__).resolve().parents[1]
PYTHON = str(ROOT / ".venv/bin/python")


def check_drift():
    subprocess.run([PYTHON, "-m", "churn.monitor"], cwd=ROOT, check=True)
    summary = json.loads((ROOT / "reports/monitor.json").read_text())
    print(summary)
    return summary["ks"] > summary["threshold"]


with DAG(
    "telco_daily",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
) as dag:
    check = ShortCircuitOperator(task_id="check_drift", python_callable=check_drift)
    train = BashOperator(
        task_id="train_and_register",
        cwd=str(ROOT),
        bash_command=f'"{PYTHON}" -m churn.train retrain',
    )
    check >> train
