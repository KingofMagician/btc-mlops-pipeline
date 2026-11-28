FROM apache/airflow:2.10.5-python3.12
COPY requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/airflow/ml-venv \
 && /opt/airflow/ml-venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt yfinance