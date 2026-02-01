from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator
from airflow.sensors.filesystem import FileSensor

BASELINE_PATH = "data/processed/train.csv"
NEW_DATA_PATH = "data/processed/new_data.csv"
REPORTS_DIR = "reports/monitoring"


def should_retrain() -> bool:
    reports_dir = Path(REPORTS_DIR)
    if not reports_dir.exists():
        return False

    reports = sorted(reports_dir.glob("drift_report_*.json"), key=lambda p: p.stat().st_mtime)
    if not reports:
        return False

    latest_report = reports[-1]
    with open(latest_report, "r", encoding="utf-8") as f:
        report = json.load(f)

    summary = report.get("summary", {})
    max_psi = summary.get("max_psi", 0)
    critical_count = summary.get("n_critical", 0)
    return max_psi >= 0.2 or critical_count > 0


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


with DAG(
    dag_id="credit_default_retrain_pipeline",
    description="Retraining pipeline triggered by data arrival and drift detection",
    default_args=default_args,
    start_date=datetime(2024, 1, 1),
    schedule_interval="0 2 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "retraining", "drift"],
) as dag:
    wait_for_new_data = FileSensor(
        task_id="wait_for_new_data",
        filepath=NEW_DATA_PATH,
        poke_interval=300,
        timeout=6 * 60 * 60,
        mode="poke",
    )

    run_drift_monitor = BashOperator(
        task_id="run_drift_monitor",
        bash_command=(
            "python src/monitoring/drift_monitor.py "
            f"--baseline {BASELINE_PATH} "
            f"--new-data {NEW_DATA_PATH} "
            f"--output-dir {REPORTS_DIR}"
        ),
    )

    decide_retrain = ShortCircuitOperator(
        task_id="decide_retrain",
        python_callable=should_retrain,
    )

    prepare_data = BashOperator(
        task_id="prepare_data",
        bash_command=(
            "python src/data/make_dataset.py "
            "data/raw/UCI_Credit_Card.csv data/processed/"
        ),
    )

    train_model = BashOperator(
        task_id="train_model",
        bash_command=(
            "python src/models/train.py "
            f"--train-data {BASELINE_PATH} "
            " --test-data data/processed/test.csv "
            " --model-type logistic_regression"
        ),
    )

    model_tests = BashOperator(
        task_id="model_tests",
        bash_command="pytest tests/test_models.py -q",
    )

    wait_for_new_data >> run_drift_monitor >> decide_retrain
    decide_retrain >> prepare_data >> train_model >> model_tests
