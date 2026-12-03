"""Step 3: next-hour regression forecast (global vs per-server) and a capacity verdict per server."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

FEATURES = ["lag_1", "lag_2", "lag_3", "lag_24", "hour", "is_weekday"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lag features (1, 2, 3 and 24 hours ago) plus hour of day and weekday."""
    g = df.groupby("instance")["value"]
    for lag in (1, 2, 3, 24):
        df[f"lag_{lag}"] = g.shift(lag)
    df["hour"] = df["timestamp"].dt.hour
    df["is_weekday"] = (df["timestamp"].dt.dayofweek < 5).astype(int)
    return df.dropna(subset=FEATURES)


def time_split(part: pd.DataFrame, test_frac: float = 0.2):
    """Last 20% of a server's timeline is the test set. Never split time series randomly."""
    cut = int(len(part) * (1 - test_frac))
    return part.iloc[:cut], part.iloc[cut:]


def evaluate_global(data: pd.DataFrame) -> pd.DataFrame:
    """One model trained on all servers together, compared with the naive baseline."""
    splits = [time_split(p) for _, p in data.groupby("instance")]
    train = pd.concat(s[0] for s in splits)
    test = pd.concat(s[1] for s in splits)

    results = {"Naive (next hour = this hour)": mean_absolute_error(test["value"], test["lag_1"])}
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0, n_jobs=-1),
    }
    for name, model in models.items():
        model.fit(train[FEATURES], train["value"])
        results[name] = mean_absolute_error(test["value"], model.predict(test[FEATURES]))
    return pd.DataFrame({"model": list(results), "MAE": [round(v, 2) for v in results.values()]})


def evaluate_per_server(data: pd.DataFrame):
    """One Linear Regression per server. Returns the comparison table and test-set predictions."""
    rows, preds = [], []
    for inst, part in data.groupby("instance"):
        train, test = time_split(part)
        model = LinearRegression().fit(train[FEATURES], train["value"])
        pred = model.predict(test[FEATURES])
        naive = mean_absolute_error(test["value"], test["lag_1"])
        lr = mean_absolute_error(test["value"], pred)
        rows.append({"instance": inst, "avg_cpu": round(test["value"].mean(), 2),
                     "naive_MAE": round(naive, 3), "per_server_LR_MAE": round(lr, 3),
                     "winner": "LR" if lr < naive else "naive"})
        preds.append(test.assign(pred=pred))
    return pd.DataFrame(rows), pd.concat(preds)


def capacity(df: pd.DataFrame, threshold: float = 90.0) -> pd.DataFrame:
    """Trend on daily averages. Only trust a trend when it is steep enough AND fits (R2 > 0.5)."""
    daily = df.set_index("timestamp").groupby("instance")["value"].resample("D").mean().reset_index()
    rows = []
    for inst, s in daily.groupby("instance"):
        x = np.arange(len(s)).reshape(-1, 1)
        trend = LinearRegression().fit(x, s["value"])
        slope, r2 = trend.coef_[0], trend.score(x, s["value"])
        current = trend.predict([[len(s) - 1]])[0]

        if current >= threshold:
            verdict = f"already at or above {threshold:.0f}%"
        elif slope > 0.05 and r2 > 0.5:
            verdict = f"{(threshold - current) / slope:.0f} days to {threshold:.0f}%"
        elif slope < -0.05 and r2 > 0.5:
            verdict = "falling trend"
        else:
            verdict = "no meaningful trend"
        rows.append({"instance": inst, "days": len(s), "current_avg": round(current, 1),
                     "slope_per_day": round(slope, 2), "R2": round(r2, 2), "verdict": verdict})
    return pd.DataFrame(rows)
