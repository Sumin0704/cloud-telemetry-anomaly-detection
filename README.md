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
_[2-3 sentences: what patterns you saw, such as daily cycles, spikes or slow growth. Add one chart.]_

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
