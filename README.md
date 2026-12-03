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
- **Files used:** 5 EC2 CPU utilisation series: `ec2_cpu_utilization_24ae8d`, `53ea38`, `5f5533`, `77c1ca`, `825cc2`
- **Size:** 5 instances, 1,685 hourly rows (337 per instance, about 14 days each), February to April 2014
- **Labels:** anomaly windows from `labels/combined_windows.json`, converted to a 0/1 label per timestamp
- **Cleaning:** resampled from 5-minute readings to hourly averages; filled small gaps by interpolation. An hour counts as anomalous if any part of it falls inside a labelled window.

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
| Rolling z-score | Flags hours more than 3 standard deviations from the previous 24-hour mean (shifted one hour so it never sees the future) |
| Isolation Forest | Scikit-learn model on engineered features (change since last hour, distance from rolling mean, hour of day), one model per server, contamination 5% |

### 3. Forecasting (regression)
- Features: lag values (1h, 2h, 3h and 24h ago), hour of day, weekday
- Models: Linear Regression and Random Forest Regressor, first as one global model, then Linear Regression per server
- **Time-based split:** trained on the first 80% and tested on the last 20% (never a random split, which would leak future data)

### 4. Capacity estimate
Fitted a linear trend to daily averages to estimate days until each instance reaches 90% CPU. A trend only counts when it is steep enough (more than 0.05 points per day) **and** fits the data (R² > 0.5); otherwise the result is reported as "no meaningful trend".

## Results

### Anomaly detection

**Hour by hour**
| Method | Precision | Recall | F1 | Alert hours |
| --- | --- | --- | --- | --- |
| Rolling z-score | 0.33 | 0.12 | 0.17 | 61 |
| Isolation Forest | 0.43 | 0.21 | 0.28 | 82 |

**By incident (how an on-call team sees it)**
| Method | Incidents caught | False-alert hours |
| --- | --- | --- |
| Rolling z-score | 7 / 8 | 41 |
| Isolation Forest | 8 / 8 | 50 |

![Precision/recall trade-off](images/precision_recall.png)

**Takeaway:** Hour by hour both methods look weak, but that is mostly how the labels work: NAB marks anomalies as windows several hours long, so flagging one hour of a six-hour incident still counts as five misses. Scored by incident, both methods catch nearly everything, and the real difference is false alarms. For on-call paging I'd choose the rolling z-score: it caught 7 of 8 incidents with fewer false-alert hours, and a pager that cries wolf stops being trusted. Isolation Forest fits cases where missing an incident costs more than extra alerts. Lowering the z-score threshold to 1.5 raises recall to 0.28 but more than triples the alerts (218 hours).

### Forecasting (next-hour CPU, MAE)

**One global model**
| Model | MAE |
| --- | --- |
| Naive baseline (next hour = this hour) | 2.59 |
| Linear Regression | 2.68 |
| Random Forest | 2.75 |

**One Linear Regression per server**
| Instance | Avg CPU % | Naive MAE | Per-server LR MAE | Winner |
| --- | --- | --- | --- | --- |
| 24ae8d | 0.13 | 0.025 | 0.016 | LR |
| 53ea38 | 1.83 | 0.019 | 0.016 | LR |
| 5f5533 | 38.28 | 0.171 | 0.135 | LR |
| 77c1ca | 9.48 | 11.633 | 12.031 | naive |
| 825cc2 | 92.55 | 1.092 | 1.350 | naive |

![Actual vs predicted](images/forecast.png)

**Takeaway:** A single global model lost to the naive "last value" baseline because the servers run at very different scales, from 0.1% to 90% CPU. Trained per server, Linear Regression beat the baseline on 3 of 5 servers, the ones with regular patterns such as `24ae8d`'s daily spike, which the 24-hour lag captures. On the bursty `77c1ca`, nothing beat the last value, and that one server dominates the overall error.

### Capacity
| Instance | Days of data | Current avg CPU % | Trend per day | R² | Verdict |
| --- | --- | --- | --- | --- | --- |
| 24ae8d | 15 | 0.1 | 0.00 | 0.14 | no meaningful trend |
| 53ea38 | 15 | 1.8 | 0.00 | 0.25 | no meaningful trend |
| 5f5533 | 15 | 38.3 | -0.70 | 0.88 | falling trend |
| 77c1ca | 15 | 10.6 | -0.03 | 0.00 | no meaningful trend |
| 825cc2 | 15 | 90.1 | -0.01 | 0.00 | already at or above 90% |

**Takeaway:** No server is growing toward 90%, but `825cc2` is already there, so it is a capacity risk today even without a trend. Fifteen days is also too short for reliable capacity planning; a real system would use months of history and account for weekly and monthly cycles.

## What I'd do next
- Compare each hour with the same hour on previous days (seasonality-aware baseline), so scheduled spikes like `24ae8d`'s stop triggering false alerts
- Add a level-shift check for changes like `5f5533`'s step down, which spike detectors only catch at the moment of change
- Score with NAB's own window-based scoring, and tune a separate threshold for each server
- Forecast further ahead (6 to 24 hours), where models have more room to beat the naive baseline
- Model servers, metrics and incidents as a knowledge graph, so alerts can be traced across related services

## How to run
```bash
pip install -r requirements.txt
# download NAB (github.com/numenta/NAB) and copy data/realAWSCloudwatch and labels/combined_windows.json into data/
cd src
python main.py
```

## Project structure
```
data/            # NAB CSVs + labels (see Data section)
notebooks/       # exploration
src/data.py      # load NAB files and labels, resample to hourly
src/detect.py    # z-score and Isolation Forest, hourly and incident scoring
src/forecast.py  # lag-feature regression (global and per server), capacity verdicts
src/main.py      # runs everything and saves the charts
images/          # charts used in this README
```

## Author
Sumin Kim · [linkedin.com/in/suminim](https://linkedin.com/in/suminim)
