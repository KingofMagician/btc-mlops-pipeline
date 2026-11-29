"""Kubeflow Pipelines v2 spec: ingest -> features -> train."""

import os

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

SLIM = "python:3.11-slim"


@dsl.component(base_image=SLIM, packages_to_install=["yfinance", "pandas"])
def ingest(start_date: str, raw_data: Output[Dataset]):
    import pandas as pd
    import yfinance as yf

    df = yf.download("BTC-USD", start=start_date, interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError("No data returned from yfinance")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index.name = "Date"
    df.to_csv(raw_data.path)
    print(f"Ingested {len(df)} rows")


@dsl.component(base_image=SLIM, packages_to_install=["pandas"])
def features(raw_data: Input[Dataset], features_data: Output[Dataset]):
    import pandas as pd

    df = pd.read_csv(raw_data.path, index_col=0, parse_dates=True).sort_index()
    out = pd.DataFrame(index=df.index)
    out["Close"] = df["Close"]
    out["ma7"] = df["Close"].rolling(7).mean()
    out["ma30"] = df["Close"].rolling(30).mean()
    out["volatility"] = df["Close"].pct_change().rolling(7).std()
    for lag in (1, 2, 3, 7):
        out[f"lag{lag}"] = df["Close"].shift(lag)
    out = out.dropna()
    out.to_csv(features_data.path)
    print(f"Built {out.shape[1]} columns over {len(out)} rows")


@dsl.component(
    base_image="python:3.11",
    packages_to_install=["pandas", "numpy", "scikit-learn", "xgboost", "joblib"],
)
def train(
    features_data: Input[Dataset],
    horizon: int,
    mape_threshold: float,
    model: Output[Model],
    metrics: Output[Metrics],
):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.multioutput import MultiOutputRegressor
    from xgboost import XGBRegressor

    df = pd.read_csv(features_data.path, index_col=0, parse_dates=True)
    cols = list(df.columns)
    targets = [f"t+{i}" for i in range(1, horizon + 1)]
    y = pd.concat([df["Close"].shift(-i) for i in range(1, horizon + 1)], axis=1)
    y.columns = targets
    data = df.join(y).dropna()

    def make():
        return MultiOutputRegressor(
            XGBRegressor(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.8,
                random_state=42,
                n_jobs=1,
            )
        )

    # Hold out the last `horizon` days, train only on rows that end before them
    cut = len(df) - horizon
    fit_rows = data.iloc[: cut - horizon]
    check = make().fit(fit_rows[cols], fit_rows[targets])
    pred = check.predict(df.iloc[[cut - 1]][cols])[0]
    actual = df["Close"].iloc[cut:].to_numpy()
    err = pred - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err / actual)) * 100)
    metrics.log_metric("mae", mae)
    metrics.log_metric("rmse", rmse)
    metrics.log_metric("mape", mape)
    print(f"MAE={mae:.2f} RMSE={rmse:.2f} MAPE={mape:.2f}%")

    if mape > mape_threshold:
        raise ValueError(f"MAPE {mape:.2f}% > {mape_threshold}%, model not registered")

    final = make().fit(data[cols], data[targets])
    joblib.dump({"model": final, "features": cols, "horizon": horizon}, model.path)
    model.metadata["mape"] = mape


@dsl.pipeline(
    name="btc-forecast-pipeline",
    description="Ingest BTC-USD, build features, train a 7-day XGBoost forecaster",
)
def btc_pipeline(
    start_date: str = "2018-01-01",
    horizon: int = 7,
    mape_threshold: float = 15.0,
):
    ingest_task = ingest(start_date=start_date)
    features_task = features(raw_data=ingest_task.outputs["raw_data"])
    train(
        features_data=features_task.outputs["features_data"],
        horizon=horizon,
        mape_threshold=mape_threshold,
    )


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "btc_pipeline.yaml")
    compiler.Compiler().compile(pipeline_func=btc_pipeline, package_path=out_path)
    print(f"Compiled to {out_path}")
