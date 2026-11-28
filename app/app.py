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
