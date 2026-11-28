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
