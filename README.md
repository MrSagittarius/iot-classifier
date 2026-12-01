# IoT Network Scanner & Classifier

**Automatically find and classify every device on your local network.**
No manual IPs, no subnet config, no internet — just run it.

## Quick Start

```bash
# 1. Train the model (one-time, ~20 min)
/home/jlu09406/projects/ai/ai_env/bin/python3 scripts/train_model_v2.py

# 2. Scan the network
/home/jlu09406/projects/ai/ai_env/bin/python3 scripts/network_scanner.py

# 3. View the dashboard
/home/jlu09406/projects/ai/ai_env/bin/python3 webui/server.py
# Open http://localhost:6060
```

## Project Structure

```
iot-classifier/
  data/          (5 CSV files, 1.4 GB)
  scripts/       (train_model_v2.py, network_scanner.py)
  models/        (iot_classifier_v2.pkl 2.8GB, label_encoder_v2.pkl, feature_importance_v2.csv)
  processed/     (feature_names.pkl, X_train.npy, X_test.npy, y_train.npy, y_test.npy)
  webui/         (dashboard.html, server.py, last_scan.json)
  notebooks/     (preprocessing.ipynb, model_training.ipynb)
  docs/          (project_report.md)
  README.md
```

## Key Files

| File | Purpose |
|---|---|
| `scripts/train_model_v2.py` | Trains RF classifier: 24 device types, 85 features, 2.8M samples |
| `scripts/network_scanner.py` | Auto-detects subnet, scans, classifies all devices |
| `webui/dashboard.html` | Dashboard: IP, MAC, hostname, type, confidence |
| `webui/server.py` | Serves dashboard on port 6060 |
| `data/` | CIC_IoT_2022 datasets (5 files, 2.8M labeled flows) |
| `models/iot_classifier_v2.pkl` | Trained v2 model (2.8 GB, 200 trees) |
| `models/label_encoder_v2.pkl` | Label encoder (24 device types) |
| `models/feature_importance_v2.csv` | Feature rankings |

## How It Works

1. **Auto-detect** — finds your IP, gateway, subnet from the active interface
2. **Discover** — pings the entire local subnet (no manual CIDR)
3. **Classify** — feeds each device's network features into the v2 model
4. **Display** — dashboard with IP, MAC, type, and confidence

## Model Specs

- **Algorithm:** RandomForestClassifier (sklearn)
- **Accuracy:** 81.3% on 692K test samples
- **F1 weighted:** 0.8339
- **Device types:** 24 (PC, Camera, Audio, router, smartphone, Plug, TV, Hub, etc.)
- **Features:** 85 (76 CIC flow features + 9 engineered ratios)

## Python Environment

Uses `~/projects/ai/ai_env` (numpy, pandas, scikit-learn, numpy).

```bash
/home/jlu09406/projects/ai/ai_env/bin/python3
```
# iot-classifier
