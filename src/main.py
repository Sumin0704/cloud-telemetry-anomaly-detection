"""Run the whole project: load -> detect anomalies -> forecast -> capacity -> charts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_all
from detect import add_isolation_forest, add_zscore, score, threshold_sweep
from forecast import capacity, evaluate

IMAGES = Path(__file__).resolve().parent.parent / "images"
IMAGES.mkdir(exist_ok=True)


def plot_overview(df):
    instances = df["instance"].unique()
    fig, axes = plt.subplots(len(instances), 1, figsize=(12, 2.4 * len(instances)), sharex=False)
    if len(instances) == 1:
        axes = [axes]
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


def plot_forecast(test):
    inst = test["instance"].iloc[0]
    part = test[test["instance"] == inst]
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(part["timestamp"], part["value"], lw=1, label="actual", color="#3b6ea8")
    ax.plot(part["timestamp"], part["pred_lr"], lw=1, label="predicted (linear regression)", color="#e08a2c")
    ax.set_title(f"Next-hour forecast: {inst}", loc="left", fontsize=10)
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
    print(score(df).to_string(index=False))
    print("\n   z-score threshold trade-off:")
    print(threshold_sweep(df).to_string(index=False))

    print("\n3) Next-hour forecast (MAE, lower is better)")
    table, test = evaluate(df.copy())
    print(table.to_string(index=False))

    print("\n4) Capacity: days until 90% CPU")
    print(capacity(df).to_string(index=False))

    plot_overview(df)
    plot_forecast(test)
    print(f"\nCharts saved to {IMAGES}")
