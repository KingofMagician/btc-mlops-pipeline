import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from src.features import FEATURES, HORIZON, TARGETS, build_features, build_targets, forecast

RAW_PATH = os.getenv("RAW_DATA_PATH", "data/raw/btc.csv")
MODEL_DIR = os.getenv("MODEL_DIR", "models")
MAPE_THRESHOLD = float(os.getenv("MAPE_THRESHOLD", "15"))


def load_data(path=RAW_PATH):
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


def make_model():
    return MultiOutputRegressor(
        XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=1,
        )
    )


def fit(df):
    data = build_features(df).join(build_targets(df["Close"])).dropna()
    model = make_model()
    model.fit(data[FEATURES], data[TARGETS])
    return {"model": model, "recent": df[["Close", "Volume"]].tail(120)}


def evaluate(df):
    cut = len(df) - HORIZON
    train_df, test = df.iloc[:cut], df["Close"].iloc[cut:].to_numpy()
    preds = np.array([p["predicted_close"] for p in forecast(fit(train_df), train_df)])
    naive = np.full(HORIZON, train_df["Close"].iloc[-1])
    err = preds - test
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.mean(np.abs(err / test)) * 100),
        "naive_mape": float(np.mean(np.abs((naive - test) / test)) * 100),
    }


def main():
    df = load_data()
    metrics = evaluate(df)
    print("Validation (last 7 days):", json.dumps(metrics, indent=2))
    if metrics["mape"] > MAPE_THRESHOLD:
        print(f"MAPE {metrics['mape']:.2f}% > threshold {MAPE_THRESHOLD}%. Model NOT registered.")
        sys.exit(1)
    bundle = fit(df)
    now = datetime.now(timezone.utc)
    bundle.update(
        version="v" + now.strftime("%Y%m%d%H%M"),
        trained_at=now.isoformat(),
        last_date=str(df.index[-1].date()),
    )
    metrics.update(
        model_version=bundle["version"],
        trained_at=bundle["trained_at"],
        train_rows=len(df),
        last_data_date=bundle["last_date"],
    )
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(bundle, os.path.join(MODEL_DIR, "model.pkl"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Model {bundle['version']} registered in {MODEL_DIR}/")
    print(forecast(bundle, df))


if __name__ == "__main__":
    main()
