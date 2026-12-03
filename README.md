# Cloud Telemetry Anomaly Detection & Capacity Forecasting

Detecting anomalies and forecasting resource usage on real AWS CloudWatch server metrics, using Python, Pandas, NumPy and Scikit-learn.

> **Why I built this:** This project applies to cloud infrastructure: spotting unhealthy servers and predicting when they'll run out of capacity.

---

## Problem

Cloud services produce constant telemetry (CPU, memory, network). Operators need to:
1. **Catch real incidents** without drowning in false alerts.
2. **Predict resource growth**, so capacity is added before a server runs out.

## Data

- **Source:** [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB), `realAWSCloudwatch`
- **Files used:** _[list the files, e.g. ec2_cpu_utilization_24ae8d.csv, ...]_
- **Size:** _[X instances, Y rows, date range]_
- **Labels:** anomaly windows from `labels/combined_windows.json`, converted to a 0/1 label per timestamp
- **Cleaning:** _[e.g. resampled from 5-minute to hourly data, filled N gaps by interpolation]_

## Approach

### 1. Exploration
Three patterns stood out across the 5 CPU series (hourly averages, shaded areas are NAB's labelled anomaly windows):

1. **Daily scheduled spikes are normal, not anomalies.** Server `24ae8d` jumps from about 0.12% to 0.23% CPU at the same time every day, most likely a scheduled job. A detector that only compares against the last 24 hours flags every one of these as an anomaly, so it needs to account for daily seasonality to avoid false alerts.
2. **Some anomalies are level shifts, not spikes.** Server `5f5533` steps down from about 47% to 43% and later to 38% CPU, then stays at each new level. The labelled anomalies sit at these change points. A spike detector catches the moment of change but then treats the new level as normal, so level shifts need their own check.
3. **A real incident shows up as a sudden drop.** Server `825cc2` runs at 90-95% CPU, then falls to about 25% for several hours on 16 April before recovering. Anomalies can mean usage going *down* (a crash or outage), not only up. Its constant near-90% load is also a capacity risk, even though there is no upward trend.

The servers also run at very different scales (from under 1% to over 90% CPU), so each instance needs its own baseline and thresholds rather than one global rule.

![Telemetry with labelled anomalies](images/telemetry_overview.png)

### 2. Anomaly detection
| Method | How it works |
| --- | --- |
| Rolling z-score | Flags points more than _[3]_ standard deviations from the previous 24-hour mean |
| Isolation Forest | Scikit-learn model on engineered features: _[change since last hour, distance from rolling mean, hour of day]_ |

### 3. Forecasting (regression)
- Features: lag values (_[1h, 2h, 3h, 24h]_), hour of day, weekday
- Models: Linear Regression, Random Forest Regressor
- **Time-based split:** trained on the first 80% and tested on the last 20% (never a random split, which would leak future data)

### 4. Capacity estimate
Fitted a linear trend to daily averages to estimate days until each instance reaches _[90%]_ CPU.

## Results

### Anomaly detection
| Method | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Rolling z-score | _[ ]_ | _[ ]_ | _[ ]_ |
| Isolation Forest | _[ ]_ | _[ ]_ | _[ ]_ |

**Takeaway:** _[e.g. "The z-score raised fewer false alerts but missed more incidents. For on-call paging I'd choose ___ because ___."]_

### Forecasting (next-hour CPU, MAE)
| Model | MAE |
| --- | --- |
| Naive baseline (next hour = this hour) | _[ ]_ |
| Linear Regression | _[ ]_ |
| Random Forest | _[ ]_ |

![Actual vs predicted](images/forecast.png)

### Capacity
| Instance | Current avg CPU | Growth per day | Days to 90% |
| --- | --- | --- | --- |
| _[ ]_ | _[ ]_ | _[ ]_ | _[ ]_ |

## What I'd do next
- _[e.g. seasonal decomposition (STL) before scoring anomalies]_
- _[e.g. a separate threshold for each instance instead of one global one]_
- _[e.g. scale to thousands of instances with scheduled batch scoring]_
- _[e.g. model servers, metrics and incidents as a knowledge graph]_

## How to run
```bash
pip install -r requirements.txt
python src/main.py
```

## Project structure
```
data/            # NAB CSVs + labels (see Data section)
notebooks/       # exploration
src/main.py      # cleaning, detection, forecasting, capacity
images/          # charts used in this README
```

## Author
Sumin Kim · [linkedin.com/in/suminim](https://linkedin.com/in/suminim)
