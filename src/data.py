"""Step 1: load NAB AWS CloudWatch files and their anomaly labels into one clean DataFrame."""
import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_DIR = DATA_DIR / "realAWSCloudwatch"
LABELS_FILE = DATA_DIR / "combined_windows.json"

# Start with CPU files. Add more names here once everything works.
FILES = [
    "ec2_cpu_utilization_24ae8d.csv",
    "ec2_cpu_utilization_53ea38.csv",
    "ec2_cpu_utilization_5f5533.csv",
    "ec2_cpu_utilization_77c1ca.csv",
    "ec2_cpu_utilization_825cc2.csv",
]


def load_labels() -> dict:
    """Anomaly windows, keyed like 'realAWSCloudwatch/<file>.csv' -> [[start, end], ...]."""
    with open(LABELS_FILE) as f:
        return json.load(f)


def load_instance(filename: str, windows: list) -> pd.DataFrame:
    """One server's metric, with an is_anomaly column from the label windows."""
    df = pd.read_csv(CSV_DIR / filename)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp")

    df["is_anomaly"] = False
    for start, end in windows:
        in_window = df["timestamp"].between(pd.to_datetime(start), pd.to_datetime(end))
        df.loc[in_window, "is_anomaly"] = True

    df["instance"] = filename.replace("ec2_cpu_utilization_", "").replace(".csv", "")
    return df


def load_all(resample: str = "1h") -> pd.DataFrame:
    """All instances in one DataFrame, resampled to a regular interval (default hourly)."""
    labels = load_labels()
    frames = []
    for name in FILES:
        if not (CSV_DIR / name).exists():
            print(f"  skipping {name}: not found in {CSV_DIR}")
            continue
        raw = load_instance(name, labels.get(f"realAWSCloudwatch/{name}", []))
        hourly = (raw.set_index("timestamp")
                     .resample(resample)
                     .agg({"value": "mean", "is_anomaly": "max"}))
        hourly["value"] = hourly["value"].interpolate(limit_direction="both")  # fill small gaps
        hourly["is_anomaly"] = hourly["is_anomaly"].fillna(False).astype(bool)
        hourly["instance"] = raw["instance"].iloc[0]
        frames.append(hourly.reset_index())
    if not frames:
        raise FileNotFoundError("No data files loaded. Check the Day 0 setup steps.")
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    df = load_all()
    print(df.head())
    print("\nRows per instance:\n", df.groupby("instance").size())
    print("\nAnomaly hours per instance:\n", df.groupby("instance")["is_anomaly"].sum())
