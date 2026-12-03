"""Step 2: anomaly detection two ways, scored against NAB's labels."""
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score


def add_zscore(df: pd.DataFrame, window: int = 24, threshold: float = 3.0) -> pd.DataFrame:
    """Rolling z-score. shift(1) means each point is compared only with the PAST (no peeking ahead)."""
    g = df.groupby("instance")["value"]
    df["roll_mean"] = g.transform(lambda s: s.rolling(window, min_periods=window // 2).mean().shift(1))
    df["roll_std"] = g.transform(lambda s: s.rolling(window, min_periods=window // 2).std().shift(1))
    df["zscore"] = (df["value"] - df["roll_mean"]) / df["roll_std"]
    df["anom_z"] = df["zscore"].abs() > threshold
    return df


def add_isolation_forest(df: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """Isolation Forest on simple engineered features, fitted separately for each instance."""
    df["diff_1h"] = df.groupby("instance")["value"].diff()
    df["dev_from_mean"] = df["value"] - df["roll_mean"]
    df["hour"] = df["timestamp"].dt.hour
    features = ["value", "diff_1h", "dev_from_mean", "hour"]

    df["anom_iso"] = False
    for inst, part in df.groupby("instance"):
        X = part[features].fillna(0)
        model = IsolationForest(contamination=contamination, random_state=0)
        df.loc[part.index, "anom_iso"] = model.fit_predict(X) == -1
    return df


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Precision, recall and F1 for each method against the true labels."""
    valid = df["roll_mean"].notna()
    y = df.loc[valid, "is_anomaly"]
    rows = []
    for col, name in [("anom_z", "Rolling z-score"), ("anom_iso", "Isolation Forest")]:
        pred = df.loc[valid, col]
        rows.append({
            "method": name,
            "precision": round(precision_score(y, pred, zero_division=0), 2),
            "recall": round(recall_score(y, pred, zero_division=0), 2),
            "f1": round(f1_score(y, pred, zero_division=0), 2),
        })
    return pd.DataFrame(rows)


def threshold_sweep(df: pd.DataFrame, thresholds=(2.0, 2.5, 3.0, 3.5)) -> pd.DataFrame:
    """How precision and recall trade off as the z-score threshold changes."""
    valid = df["zscore"].notna()
    y = df.loc[valid, "is_anomaly"]
    rows = []
    for t in thresholds:
        pred = df.loc[valid, "zscore"].abs() > t
        rows.append({"threshold": t,
                     "precision": round(precision_score(y, pred, zero_division=0), 2),
                     "recall": round(recall_score(y, pred, zero_division=0), 2)})
    return pd.DataFrame(rows)
