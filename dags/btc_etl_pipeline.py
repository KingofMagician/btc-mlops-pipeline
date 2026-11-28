import os
from datetime import datetime, timedelta

import pandas as pd
import requests
from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

APP_DIR = "/opt/airflow"
PY = f"{APP_DIR}/ml-venv/bin/python"
API_URL = os.environ.get("API_URL", "http://api:5000")
REQUIRED = ["Open", "High", "Low", "Close", "Volume"]


def preprocess_features():
    df = pd.read_csv(f"{APP_DIR}/data/raw/btc.csv", index_col=0, parse_dates=True)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise AirflowFailException(f"Missing columns: {missing}")
    if len(df) < 200:
        raise AirflowFailException(f"Too few rows: {len(df)}")
    if df[REQUIRED].isna().any().any():
        raise AirflowFailException("NaNs found in raw data")
    print(f"Data OK: {len(df)} rows, {df.index.min().date()} to {df.index.max().date()}")


def reload_api():
    headers = {"X-API-Key": os.environ["API_KEY"]} if os.environ.get("API_KEY") else {}
    r = requests.post(f"{API_URL}/reload", headers=headers, timeout=30)
    r.raise_for_status()
    print(r.text)


with DAG(
    dag_id="btc_etl_pipeline",
    start_date=datetime(2026, 11, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["btc", "mlops"],
) as dag:
    fetch_data = BashOperator(
        task_id="fetch_data",
        bash_command=f"cd {APP_DIR} && {PY} -m src.etl_fetch",
    )
    preprocess = PythonOperator(
        task_id="preprocess_features", python_callable=preprocess_features
    )
    # train_forecast exits 1 when MAPE > MAPE_THRESHOLD, so the model is not registered
    train_evaluate = BashOperator(
        task_id="train_evaluate",
        bash_command=f"cd {APP_DIR} && {PY} -m src.train_forecast",
        retries=0,
    )
    reload_task = PythonOperator(task_id="reload_api", python_callable=reload_api)

    fetch_data >> preprocess >> train_evaluate >> reload_task