"""Step 3: next-hour regression forecast and a simple capacity (days-to-threshold) estimate."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

FEATURES = ["lag_1", "lag_2", "lag_3", "lag_24", "hour", "is_weekday"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("instance")["value"]
    for lag in (1, 2, 3, 24):
        df[f"lag_{lag}"] = g.shift(lag)
    df["hour"] = df["timestamp"].dt.hour
    df["is_weekday"] = (df["timestamp"].dt.dayofweek < 5).astype(int)
    return df


def time_split(df: pd.DataFrame, test_frac: float = 0.2):
    """Last 20% of each instance's timeline is the test set. Never split time series randomly."""
    train_parts, test_parts = [], []
    for _, part in df.dropna(subset=FEATURES).groupby("instance"):
        cut = int(len(part) * (1 - test_frac))
        train_parts.append(part.iloc[:cut])
        test_parts.append(part.iloc[cut:])
    return pd.concat(train_parts), pd.concat(test_parts)


def evaluate(df: pd.DataFrame):
    df = add_features(df)
    train, test = time_split(df)
    results = {"Naive (next hour = this hour)": mean_absolute_error(test["value"], test["lag_1"])}

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0, n_jobs=-1),
    }
    preds = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train["value"])
        preds[name] = model.predict(test[FEATURES])
        results[name] = mean_absolute_error(test["value"], preds[name])

    table = pd.DataFrame({"model": list(results), "MAE": [round(v, 2) for v in results.values()]})
    return table, test.assign(pred_lr=preds["Linear Regression"])


def capacity(df: pd.DataFrame, threshold: float = 90.0) -> pd.DataFrame:
    """Fit a straight-line trend to daily averages; estimate days until the threshold is reached."""
    daily = df.set_index("timestamp").groupby("instance")["value"].resample("D").mean().reset_index()
    rows = []
    for inst, s in daily.groupby("instance"):
        y = s["value"].values
        x = np.arange(len(y)).reshape(-1, 1)
        trend = LinearRegression().fit(x, y)
        slope = trend.coef_[0]
        current = trend.predict([[len(y) - 1]])[0]
        days = (threshold - current) / slope if slope > 0.05 else np.inf  # flat or falling = no risk
        rows.append({"instance": inst, "current_avg": round(current, 1),
                     "growth_per_day": round(slope, 2),
                     "days_to_threshold": "no upward trend" if np.isinf(days) else round(days, 1)})
    return pd.DataFrame(rows)
