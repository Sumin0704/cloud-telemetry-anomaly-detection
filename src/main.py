"""Run the whole project: load -> detect anomalies -> forecast -> capacity -> charts.

Usage (from the src folder):  python main.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import FILES, load_all, load_labels
from detect import add_isolation_forest, add_zscore, score_hourly, score_incidents, threshold_sweep
from forecast import add_features, capacity, evaluate_global, evaluate_per_server

IMAGES = Path(__file__).resolve().parent.parent / "images"
IMAGES.mkdir(exist_ok=True)


def label_windows_by_instance() -> dict:
    labels = load_labels()
    return {name.replace("ec2_cpu_utilization_", "").replace(".csv", ""): labels.get(f"realAWSCloudwatch/{name}", [])
            for name in FILES}


def plot_overview(df):
    instances = df["instance"].unique()
    fig, axes = plt.subplots(len(instances), 1, figsize=(12, 2.4 * len(instances)))
    for ax, inst in zip(axes, instances):
        part = df[df["instance"] == inst]
        ax.plot(part["timestamp"], part["value"], lw=0.8, color="#3b6ea8")
        ax.fill_between(part["timestamp"], part["value"].min(), part["value"].max(),
                        where=part["is_anomaly"], color="#d9534f", alpha=0.25, label="labelled anomaly")
        flagged = part[part["anom_z"]]
        ax.scatter(flagged["timestamp"], flagged["value"], s=12, color="black", label="z-score flag", zorder=3)
        ax.set_title(inst, fontsize=9, loc="left")
        ax.set_ylabel("CPU %")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(IMAGES / "telemetry_overview.png", dpi=120)


def plot_precision_recall(sweep):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(sweep["recall"], sweep["precision"], marker="o")
    for _, r in sweep.iterrows():
        ax.annotate(f"t={r['threshold']}", (r["recall"], r["precision"]), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Z-score threshold trade-off")
    fig.tight_layout()
    fig.savefig(IMAGES / "precision_recall.png", dpi=120)


def plot_forecast(preds, inst="24ae8d"):
    part = preds[preds["instance"] == inst]
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(part["timestamp"], part["value"], lw=1, label="actual", color="#3b6ea8")
    ax.plot(part["timestamp"], part["pred"], lw=1, label="predicted (per-server linear regression)", color="#e08a2c")
    ax.set_title(f"Next-hour CPU forecast: {inst}", loc="left", fontsize=10)
    ax.set_ylabel("CPU %")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMAGES / "forecast.png", dpi=120)


if __name__ == "__main__":
    print("1) Loading data...")
    df = load_all()
    print(f"   {df['instance'].nunique()} instances, {len(df)} hourly rows, "
          f"{df['timestamp'].min():%Y-%m-%d} to {df['timestamp'].max():%Y-%m-%d}")

    print("\n2) Anomaly detection")
    df = add_zscore(df)
    df = add_isolation_forest(df)
    print("   Hour by hour:")
    print(score_hourly(df).to_string(index=False))
    print("\n   By incident (on-call view):")
    print(score_incidents(df, label_windows_by_instance()).to_string(index=False))
    sweep = threshold_sweep(df)
    print("\n   Z-score threshold trade-off:")
    print(sweep.to_string(index=False))

    print("\n3) Next-hour forecast (MAE, lower is better)")
    data = add_features(df[["timestamp", "instance", "value"]].copy())
    print("   One global model:")
    print(evaluate_global(data).to_string(index=False))
    per_server, preds = evaluate_per_server(data)
    print("\n   One model per server:")
    print(per_server.to_string(index=False))

    print("\n4) Capacity: trend on daily averages")
    print(capacity(df).to_string(index=False))

    plot_overview(df)
    plot_precision_recall(sweep)
    plot_forecast(preds)
    print(f"\nCharts saved to {IMAGES}")
