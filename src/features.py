import numpy as np
import pandas as pd

HORIZON = 7
FEATURES = [
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_7",
    "ma7_ratio",
    "ma30_ratio",
    "vol_7",
    "vol_30",
    "vol_chg",
]
TARGETS = [f"h{h}" for h in range(1, HORIZON + 1)]


def build_features(df):
    close = df["Close"]
    ret = close.pct_change()
    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret
    out["ret_2"] = close.pct_change(2)
    out["ret_3"] = close.pct_change(3)
    out["ret_7"] = close.pct_change(7)
    out["ma7_ratio"] = close / close.rolling(7).mean() - 1
    out["ma30_ratio"] = close / close.rolling(30).mean() - 1
    out["vol_7"] = ret.rolling(7).std()
    out["vol_30"] = ret.rolling(30).std()
    out["vol_chg"] = df["Volume"].pct_change(7)
    return out.replace([np.inf, -np.inf], np.nan)


def build_targets(close):
    return pd.DataFrame({f"h{h}": close.shift(-h) / close - 1 for h in range(1, HORIZON + 1)})


def forecast(bundle, df, days=HORIZON):
    if not 1 <= days <= HORIZON:
        raise ValueError(f"forecast_days must be between 1 and {HORIZON}")
    feats = build_features(df)
    if len(feats) == 0:
        raise ValueError("Empty history")
    x = feats[FEATURES].iloc[[-1]]
    if x.isna().any().any():
        raise ValueError("Not enough clean history (need at least 40 daily rows)")
    rets = bundle["model"].predict(x)[0]
    last_close = float(df["Close"].iloc[-1])
    last_date = pd.to_datetime(df.index[-1])
    out = []
    for i in range(days):
        date = (last_date + pd.Timedelta(days=i + 1)).strftime("%Y-%m-%d")
        out.append({"date": date, "predicted_close": round(last_close * (1 + float(rets[i])), 2)})
    return out
