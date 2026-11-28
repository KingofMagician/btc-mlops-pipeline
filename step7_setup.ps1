# Run from the repo root with the venv active
function W($p, $t) {
  $d = Split-Path $p -Parent
  if ($d -and -not (Test-Path $d)) { New-Item -ItemType Directory -Force $d | Out-Null }
  $full = Join-Path (Get-Location) $p
  [IO.File]::WriteAllText($full, (($t -replace "`r`n", "`n") + "`n"), (New-Object Text.UTF8Encoding $false))
  Write-Host "wrote $p"
}

$pv = (python -c "import sys; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor))").Trim()
$pins = pip freeze | Select-String -Pattern "^(flask|gunicorn|pandas|numpy|scikit-learn|xgboost|joblib)==" | ForEach-Object { $_.Line }
if (-not ($pins -match "(?i)^xgboost==")) { throw "xgboost not found in pip freeze" }
W "requirements.txt" ($pins -join "`n")

W "pyproject.toml" @'
[tool.black]
line-length = 100
'@

W ".flake8" @'
[flake8]
max-line-length = 100
exclude = .venv,__pycache__
'@

W "pytest.ini" @'
[pytest]
pythonpath = .
testpaths = tests
'@

W "requirements-dev.txt" @'
-r requirements.txt
yfinance
requests
pytest
flake8
black
kfp
'@

W ".dockerignore" @'
.git
.venv
__pycache__
*.pyc
data
models
tests
dags
kubeflow
k8s
.github
*.md
'@

$df = @'
ARG PYTHON_VERSION=__PYV__

FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements.txt .
RUN sed 's/^xgboost==/xgboost-cpu==/' requirements.txt > requirements-docker.txt \
    && pip install --prefix=/install -r requirements-docker.txt

FROM python:${PYTHON_VERSION}-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000 \
    MODEL_DIR=/app/models \
    SEED_DIR=/app/seed_model \
    LOG_LEVEL=INFO
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /install /usr/local
COPY --chown=appuser:appuser app/app.py ./app.py
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser seed_model ./seed_model
RUN mkdir -p /app/models && chown appuser:appuser /app/models
USER appuser
EXPOSE 5000
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 2 --timeout 60 --access-logfile - app:app"]
'@
W "app/Dockerfile" $df.Replace('__PYV__', $pv)

W "app/app.py" @'
import hmac
import json
import logging
import os
import shutil
import time

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from src.features import HORIZON, forecast

MODEL_DIR = os.getenv("MODEL_DIR", "models")
SEED_DIR = os.getenv("SEED_DIR", "seed_model")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
MODEL_STAGE = os.getenv("MODEL_STAGE", "production")
API_KEY = os.getenv("API_KEY", "")
MIN_HISTORY = 40

logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("btc-api")

app = Flask(__name__)
START_TIME = time.time()
STATE = {"bundle": None, "metrics": None, "mtime": None}


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def error(message, status):
    return jsonify({"error": message, "status": status}), status


def model_path():
    return os.path.join(MODEL_DIR, "model.pkl")


def seed_model_dir():
    """Copy the bundled seed model into an empty MODEL_DIR (for example a fresh PVC)."""
    if os.path.exists(model_path()) or not os.path.isdir(SEED_DIR):
        return
    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        for name in ("metrics.json", "model.pkl"):
            src = os.path.join(SEED_DIR, name)
            if os.path.exists(src):
                tmp = os.path.join(MODEL_DIR, f".{name}.{os.getpid()}.tmp")
                shutil.copy2(src, tmp)
                os.replace(tmp, os.path.join(MODEL_DIR, name))
        log.info("Seeded %s from %s", MODEL_DIR, SEED_DIR)
    except OSError:
        log.exception("Could not seed model dir")


def load_model():
    seed_model_dir()
    path = model_path()
    if not os.path.exists(path):
        STATE.update(bundle=None, metrics=None, mtime=None)
        log.warning("No model found at %s", path)
        return False
    STATE["bundle"] = joblib.load(path)
    STATE["mtime"] = os.path.getmtime(path)
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            STATE["metrics"] = json.load(f)
    log.info("Loaded model %s", STATE["bundle"].get("version"))
    return True


def maybe_reload():
    """Reload when model.pkl changed on disk, so every worker and replica sees retrains."""
    path = model_path()
    mtime = os.path.getmtime(path) if os.path.exists(path) else None
    if mtime != STATE["mtime"]:
        load_model()


def history_to_df(history):
    if not isinstance(history, list) or len(history) < MIN_HISTORY:
        raise ApiError(f"history must be a list of at least {MIN_HISTORY} daily records")
    try:
        df = pd.DataFrame(history)
        missing = {"date", "close", "volume"} - set(df.columns)
        if missing:
            raise ApiError(f"history records are missing fields: {sorted(missing)}")
        df["date"] = pd.to_datetime(df["date"])
        df["close"] = pd.to_numeric(df["close"])
        df["volume"] = pd.to_numeric(df["volume"])
    except ApiError:
        raise
    except (ValueError, TypeError) as exc:
        raise ApiError(f"invalid history values: {exc}")
    if df[["close", "volume"]].isna().any().any() or (df["close"] <= 0).any():
        raise ApiError("history close/volume must be non-null and close must be positive")
    df = df.rename(columns={"close": "Close", "volume": "Volume"})
    return df.set_index("date").sort_index()[["Close", "Volume"]]


def parse_payload(data):
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ApiError("JSON body must be an object")
    days = data.get("forecast_days", HORIZON)
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= HORIZON:
        raise ApiError(f"forecast_days must be an integer between 1 and {HORIZON}")
    history = data.get("history")
    return days, (history_to_df(history) if history is not None else None)


@app.get("/health")
def health():
    maybe_reload()
    bundle = STATE["bundle"]
    return jsonify(
        {
            "status": "ok",
            "uptime_seconds": round(time.time() - START_TIME, 1),
            "model_loaded": bundle is not None,
            "model_version": bundle.get("version") if bundle else None,
            "model_stage": MODEL_STAGE,
        }
    )


@app.post("/predict")
def predict():
    try:
        maybe_reload()
        bundle = STATE["bundle"]
        if bundle is None:
            raise ApiError("Model not loaded", 503)
        data = None
        if request.get_data().strip():
            data = request.get_json(force=True, silent=True)
            if data is None:
                raise ApiError("Request body must be valid JSON")
        days, df = parse_payload(data)
        if df is None:
            df = bundle["recent"]
        preds = forecast(bundle, df, days)
        return jsonify(
            {
                "model_version": bundle.get("version"),
                "forecast_days": days,
                "last_observed_date": str(pd.to_datetime(df.index[-1]).date()),
                "last_observed_close": round(float(df["Close"].iloc[-1]), 2),
                "predictions": preds,
            }
        )
    except ApiError as exc:
        return error(str(exc), exc.status)
    except ValueError as exc:
        return error(str(exc), 400)
    except Exception:
        log.exception("Prediction failed")
        return error("Internal server error", 500)


@app.get("/metrics")
def metrics():
    try:
        maybe_reload()
        if STATE["metrics"] is None:
            return error("No metrics available", 503)
        return jsonify(STATE["metrics"])
    except Exception:
        log.exception("Metrics failed")
        return error("Internal server error", 500)


@app.post("/reload")
def reload_model():
    try:
        if API_KEY and not hmac.compare_digest(request.headers.get("X-API-Key", ""), API_KEY):
            return error("Unauthorized", 401)
        if not load_model():
            return error("Model file not found", 503)
        return jsonify({"status": "reloaded", "model_version": STATE["bundle"].get("version")})
    except Exception:
        log.exception("Reload failed")
        return error("Internal server error", 500)


@app.errorhandler(404)
def not_found(_):
    return error("Not found", 404)


@app.errorhandler(405)
def method_not_allowed(_):
    return error("Method not allowed", 405)


@app.errorhandler(500)
def server_error(_):
    return error("Internal server error", 500)


try:
    load_model()
except Exception:
    log.exception("Initial model load failed")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
'@

W "tests/test_app.py" @'
import json

import joblib
import numpy as np
import pandas as pd
import pytest

import app.app as api
from src.train_forecast import fit


def synthetic_df(n=250):
    rng = np.random.default_rng(1)
    close = 30000 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    idx = pd.date_range("2025-01-01", periods=n, freq="D", name="Date")
    return pd.DataFrame({"Close": close, "Volume": rng.uniform(1e9, 3e10, n)}, index=idx)


def history_payload(n=60):
    df = synthetic_df(n)
    return [
        {"date": d.strftime("%Y-%m-%d"), "close": float(r.Close), "volume": float(r.Volume)}
        for d, r in df.iterrows()
    ]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("models")
    bundle = fit(synthetic_df())
    bundle.update(version="vtest", trained_at="2026-01-01T00:00:00+00:00", last_date="2025-09-07")
    joblib.dump(bundle, model_dir / "model.pkl")
    (model_dir / "metrics.json").write_text(json.dumps({"mae": 1.0, "rmse": 2.0, "mape": 3.0}))
    api.MODEL_DIR = str(model_dir)
    api.API_KEY = "secret"
    api.load_model()
    return api.app.test_client()


def test_health(client):
    r = client.get("/health")
    body = r.get_json()
    assert r.status_code == 200
    assert body["status"] == "ok"
    assert body["model_version"] == "vtest"
    assert body["uptime_seconds"] >= 0


def test_predict_default_returns_7_days(client):
    r = client.post("/predict")
    body = r.get_json()
    assert r.status_code == 200
    assert len(body["predictions"]) == 7
    assert {"date", "predicted_close"} <= set(body["predictions"][0])


def test_predict_forecast_days(client):
    r = client.post("/predict", json={"forecast_days": 3})
    assert r.status_code == 200
    assert len(r.get_json()["predictions"]) == 3


@pytest.mark.parametrize("bad", [0, 8, "x", True, 2.5, None])
def test_predict_invalid_forecast_days(client, bad):
    r = client.post("/predict", json={"forecast_days": bad})
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_predict_invalid_json(client):
    r = client.post("/predict", data="{not json", content_type="application/json")
    assert r.status_code == 400


def test_predict_body_not_object(client):
    assert client.post("/predict", json=[1, 2]).status_code == 400


def test_predict_custom_history(client):
    r = client.post("/predict", json={"history": history_payload(), "forecast_days": 5})
    body = r.get_json()
    assert r.status_code == 200
    assert len(body["predictions"]) == 5


def test_predict_history_too_short(client):
    assert client.post("/predict", json={"history": history_payload(10)}).status_code == 400


def test_predict_history_bad_values(client):
    hist = history_payload()
    hist[0]["close"] = None
    assert client.post("/predict", json={"history": hist}).status_code == 400


def test_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.get_json()["mape"] == 3.0


def test_reload_requires_api_key(client):
    assert client.post("/reload").status_code == 401
    r = client.post("/reload", headers={"X-API-Key": "secret"})
    assert r.status_code == 200
    assert r.get_json()["model_version"] == "vtest"


def test_unknown_route_is_json_404(client):
    r = client.get("/nope")
    assert r.status_code == 404
    assert r.get_json()["error"] == "Not found"


def test_predict_without_model_returns_503(client, monkeypatch):
    monkeypatch.setitem(api.STATE, "bundle", None)
    monkeypatch.setattr(api, "maybe_reload", lambda: None)
    assert client.post("/predict").status_code == 503


def test_seed_model_dir_copies_seed_into_empty_dir(tmp_path, monkeypatch):
    seed, target = tmp_path / "seed", tmp_path / "target"
    seed.mkdir()
    (seed / "model.pkl").write_bytes(b"x")
    (seed / "metrics.json").write_text("{}")
    monkeypatch.setattr(api, "SEED_DIR", str(seed))
    monkeypatch.setattr(api, "MODEL_DIR", str(target))
    api.seed_model_dir()
    assert (target / "model.pkl").read_bytes() == b"x"
    assert (target / "metrics.json").exists()
'@

W "app/__init__.py" ""
W "tests/__init__.py" ""
W "src/__init__.py" ""
$tf = "src/train_forecast.py"
$txt = [IO.File]::ReadAllText((Join-Path (Get-Location) $tf))
if ($txt -notmatch 'return \{"model": model, "recent"') {
  $txt = $txt.Replace('return {"model": model}', 'return {"model": model, "recent": df[["Close", "Volume"]].tail(120)}')
  [IO.File]::WriteAllText((Join-Path (Get-Location) $tf), $txt, (New-Object Text.UTF8Encoding $false))
  Write-Host "patched $tf"
}
New-Item -ItemType Directory -Force seed_model | Out-Null
Write-Host "Python $pv"
black app tests src
flake8 app tests src
python -m src.train_forecast
python -m pytest -q
Copy-Item models\model.pkl, models\metrics.json seed_model\ -Force
Write-Host "DONE - now run the docker build"
