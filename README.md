# 📈 End-to-End Time Series Sales Forecasting System

A **production-ready**, modular forecasting pipeline that trains four distinct model families — **ARIMA**, **Prophet**, **XGBoost**, and **LSTM** — on state-wise Indian sales data, evaluates them rigorously, auto-selects the best model per state, and exposes 8-week forecasts through a **FastAPI REST API**.

---

## 🏗️ Project Structure

```
timeforecasting/
├── data/
│   └── dataset.xlsx              ← Auto-generated or user-supplied dataset
├── models/
│   ├── saved_models/             ← Serialised model artifacts (per state)
│   ├── metrics/                  ← JSON metrics per state + summary CSV
│   └── best_model_registry.json  ← Best model per state
├── plots/                        ← Auto-saved PNG visualisations
├── logs/                         ← Pipeline log file
├── notebooks/                    ← (placeholder for EDA)
├── src/
│   ├── config.py                 ← All constants, paths, hyperparameters
│   ├── data_loader.py            ← Excel/CSV reader with schema validation
│   ├── preprocessing.py          ← Cleaning, gap-fill, outlier clip, resample
│   ├── feature_engineering.py    ← Lag, rolling, date, holiday features
│   ├── train_arima.py            ← ARIMA/SARIMA (pmdarima auto_arima)
│   ├── train_prophet.py          ← Facebook Prophet + Indian holidays
│   ├── train_xgboost.py          ← XGBoost with recursive multi-step forecast
│   ├── train_lstm.py             ← LSTM with early stopping (TensorFlow/Keras)
│   ├── evaluate.py               ← MAE / RMSE / MAPE validation
│   ├── model_selection.py        ← Picks best model per state (lowest RMSE)
│   ├── forecasting.py            ← Unified forecast() dispatcher
│   ├── utils.py                  ← Logging, serialisation, plot helpers
│   └── api.py                    ← FastAPI REST interface
├── main.py                       ← CLI entry-point
├── generate_dataset.py           ← Synthetic data generator
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## ⚡ Quick Start

### 1. Create virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate synthetic dataset
```bash
python main.py generate
```
> If you have a real dataset, place it at `data/dataset.xlsx` with columns: `Date`, `State`, `Sales`.

### 4. Train all models
```bash
python main.py train
```

### 5. Evaluate & select best model
```bash
python main.py evaluate
```

### 6. Forecast for a specific state
```bash
python main.py forecast --state Karnataka
```

### 7. Forecast all states
```bash
python main.py forecast_all
```

### 8. Start the REST API
```bash
python main.py serve
# API available at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

---

## 🌐 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/states` | List all supported states |
| GET | `/forecast/{state}` | 8-week forecast for one state |
| GET | `/forecast_all` | Forecasts for all states |
| GET | `/metrics` | Model metrics summary |
| POST | `/retrain` | Trigger background retrain |

### Example: Forecast Karnataka
```bash
curl http://localhost:8000/forecast/Karnataka
```

**Response:**
```json
{
  "state": "Karnataka",
  "model_used": "XGBoost",
  "horizon": "8 weeks",
  "forecast": [
    {"date": "2024-01-01", "forecast": 78234.50},
    {"date": "2024-01-08", "forecast": 80112.30},
    ...
  ]
}
```

---

## 🤖 Models

| Model | Library | Strengths |
|-------|---------|-----------|
| **ARIMA/SARIMA** | `pmdarima` | Statistical baseline, interpretable, ADF stationarity check |
| **Prophet** | `prophet` | Holiday effects, trend change-points, uncertainty intervals |
| **XGBoost** | `xgboost` | Non-linear patterns, feature-rich, recursive multi-step |
| **LSTM** | `tensorflow/keras` | Sequential memory, long-range dependencies |

---

## 📊 Data Engineering

- **Gap filling**: Missing dates filled with `pd.date_range`; missing sales forward-filled → back-filled → median
- **Outlier handling**: IQR × 3 clipping per state
- **Resampling**: Daily → Weekly (`W-MON`, weekly sum)
- **Leakage prevention**: All lag/rolling features are shifted; validation split is strictly time-ordered

---

## 🐳 Docker

```bash
# Build and start API
docker-compose up --build

# Run training first
docker-compose --profile training up trainer
docker-compose up forecasting-api
```

---

## 📋 Requirements

- Python 3.10+
- ~4 GB RAM (LSTM training)
- ~2 GB disk (model artifacts)

---

## 🏆 Evaluation Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **MAE** | Mean Absolute Error | Average absolute deviation |
| **RMSE** | Root Mean Squared Error | Penalises large errors more |
| **MAPE** | Mean Absolute Percentage Error | Scale-independent accuracy |

Best model is selected per state based on **lowest RMSE** on a held-out 8-week validation set.
