# PFEMS · Physics-Guided Fugitive Emissions Monitoring System

A regulatory-grade web application for detecting abnormal methane behaviour in offshore oil and gas production systems using operational production data.

---

## Features

- CSV upload with flexible column mapping
- Gas balance residual signal computation
- Anomaly detection via ARIMA, XGBoost, and LSTM
- Signal-to-noise ratio analysis
- Tiered alert system: CRITICAL / WARNING / WATCH / NORMAL
- Model ensemble agreement chart
- Dark industrial dashboard UI
- Data processed in-session only — nothing stored server-side

---

## Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
python app.py

# 3. Open browser at
http://localhost:8050
```

---

## CSV Format

Your CSV must contain columns for:

| Variable | Description |
|---|---|
| Date | Date or timestamp column |
| Produced Gas | Total gas produced (MMscf/day or consistent unit) |
| Gas Flaring | Volume flared |
| Gas Export | Volume exported |
| Fuel Gas | Volume consumed as fuel |
| Gas Injection | Volume re-injected |

Column names can be anything — you map them in the app interface.

A sample dataset is included: `sample_data.csv`

---

## Deploying to Railway (Recommended)

1. Create a free account at https://railway.app
2. Create a new project → Deploy from GitHub repo
3. Push this folder to a GitHub repository
4. Railway auto-detects Python and installs requirements.txt
5. Set the start command to: `gunicorn app:server -b 0.0.0.0:$PORT`
6. Your app will be live at a public URL

---

## Deploying to Render

1. Create account at https://render.com
2. New Web Service → connect GitHub repo
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:server -b 0.0.0.0:$PORT`
5. Free tier available

---

## Deploying to Hugging Face Spaces

1. Create a Space at https://huggingface.co/spaces
2. Select Gradio SDK → switch to custom (Docker or static)
3. Or use the `gradio` branch with a simple wrapper

---

## Alert Levels

| Level | Condition |
|---|---|
| CRITICAL | Ensemble score > 0.8 AND SNR > 3 |
| WARNING | Ensemble score > 0.5 OR SNR > 2 |
| WATCH | Ensemble score > 0.2 |
| NORMAL | Below all thresholds |

---

## Note on LSTM

The current LSTM implementation uses a sliding window mean as a lightweight proxy to avoid TensorFlow/Keras dependency for hosted deployment. To use a full deep learning LSTM, replace the `run_lstm_anomaly` function in `app.py` with a Keras LSTM model. The interface and alert pipeline remain unchanged.

---

## Privacy

All uploaded data is processed in memory during the session only. No data is written to disk or transmitted to any server beyond your hosting environment.
