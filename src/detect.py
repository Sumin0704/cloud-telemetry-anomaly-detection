"""Step 2: anomaly detection two ways, scored hour-by-hour and incident-by-incident."""
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

METHODS = [("anom_z", "Rolling z-score"), ("anom_iso", "Isolation Forest")]


def add_zscore(df: pd.DataFrame, window: int = 24, threshold: float = 3.0) -> pd.DataFrame:
    """Rolling z-score. shift(1) means each hour is compared only with the PAST (no peeking ahead)."""
    g = df.groupby("instance")["value"]
    df["roll_mean"] = g.transform(lambda s: s.rolling(window, min_periods=window // 2).mean().shift(1))
    df["roll_std"] = g.transform(lambda s: s.rolling(window, min_periods=window // 2).std().shift(1))
    df["zscore"] = (df["value"] - df["roll_mean"]) / df["roll_std"]
    df["anom_z"] = df["zscore"].abs() > threshold
    return df


def add_isolation_forest(df: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """Isolation Forest on engineered features, one model per server (their scales differ a lot)."""
    df["diff_1h"] = df.groupby("instance")["value"].diff()       # change since last hour
    df["dev_from_mean"] = df["value"] - df["roll_mean"]           # distance from rolling mean
    df["hour"] = df["timestamp"].dt.hour                          # hour of day
    features = ["diff_1h", "dev_from_mean", "hour"]

    df["anom_iso"] = False
    for _, part in df.groupby("instance"):
        model = IsolationForest(contamination=contamination, random_state=0)
        df.loc[part.index, "anom_iso"] = model.fit_predict(part[features].fillna(0).to_numpy()) == -1
    return df


def score_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Precision, recall and F1 counting every hour separately."""
    valid = df["roll_mean"].notna()
    y = df.loc[valid, "is_anomaly"]
    rows = []
    for col, name in METHODS:
        pred = df.loc[valid, col]
        rows.append({
            "method": name,
            "precision": round(precision_score(y, pred, zero_division=0), 2),
            "recall": round(recall_score(y, pred, zero_division=0), 2),
            "f1": round(f1_score(y, pred, zero_division=0), 2),
            "alert_hours": int(pred.sum()),
        })
    return pd.DataFrame(rows)


def score_incidents(df: pd.DataFrame, windows: dict) -> pd.DataFrame:
    """How an on-call team sees it: was each labelled incident flagged at least once, and how many false alerts?"""
    rows = []
    for col, name in METHODS:
        caught = total = 0
        for inst, part in df.groupby("instance"):
            part = part.set_index("timestamp")
            for start, end in windows.get(inst, []):
                total += 1
                caught += int(part.loc[pd.to_datetime(start):pd.to_datetime(end), col].any())
        false_alerts = int((df[col] & ~df["is_anomaly"]).sum())
        rows.append({"method": name, "incidents_caught": f"{caught}/{total}", "false_alert_hours": false_alerts})
    return pd.DataFrame(rows)


def threshold_sweep(df: pd.DataFrame, thresholds=(1.5, 2.0, 2.5, 3.0, 3.5)) -> pd.DataFrame:
    """How precision and recall trade off as the z-score threshold changes."""
    valid = df["zscore"].notna()
    y = df.loc[valid, "is_anomaly"]
    rows = []
    for t in thresholds:
        pred = df.loc[valid, "zscore"].abs() > t
        rows.append({"threshold": t,
                     "precision": round(precision_score(y, pred, zero_division=0), 2),
                     "recall": round(recall_score(y, pred, zero_division=0), 2),
                     "alert_hours": int(pred.sum())})
    return pd.DataFrame(rows)
