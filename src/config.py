"""Central configuration for the Time Series Forecasting Pipeline."""
from pathlib import Path

# ── Directories ────────────────────────────────────────────────────────────────
BASE_DIR          = Path(__file__).resolve().parent.parent
DATA_DIR          = BASE_DIR / "data"
MODELS_DIR        = BASE_DIR / "models"
SAVED_MODELS_DIR  = MODELS_DIR / "saved_models"
METRICS_DIR       = MODELS_DIR / "metrics"
PLOTS_DIR         = BASE_DIR / "plots"
NOTEBOOKS_DIR     = BASE_DIR / "notebooks"
LOGS_DIR          = BASE_DIR / "logs"

for _d in [DATA_DIR, SAVED_MODELS_DIR, METRICS_DIR, PLOTS_DIR, NOTEBOOKS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Dataset ────────────────────────────────────────────────────────────────────
DATASET_PATH = DATA_DIR / "dataset.xlsx"
DATE_COL     = "Date"
STATE_COL    = "State"
SALES_COL    = "Sales"

# ── Indian States ──────────────────────────────────────────────────────────────
STATES = [
    "Maharashtra", "Karnataka", "Tamil Nadu", "Delhi",
    "Gujarat", "Rajasthan", "Uttar Pradesh", "West Bengal",
    "Telangana", "Kerala",
]

# ── Forecast ───────────────────────────────────────────────────────────────────
FORECAST_HORIZON  = 8        # weeks ahead
VALIDATION_WEEKS  = 8        # held-out for evaluation
RESAMPLE_FREQ     = "W-MON"  # weekly, anchored Monday

# ── ARIMA ──────────────────────────────────────────────────────────────────────
ARIMA_CONFIG = dict(
    start_p=1, start_q=1, max_p=3, max_q=3, max_d=2,
    seasonal=True, m=52, stepwise=True, n_fits=50,
    information_criterion="aic", error_action="ignore",
    suppress_warnings=True,
)

# ── Prophet ────────────────────────────────────────────────────────────────────
PROPHET_CONFIG = dict(
    yearly_seasonality=True, weekly_seasonality=True,
    daily_seasonality=False,
    changepoint_prior_scale=0.05,
    seasonality_prior_scale=10.0,
    interval_width=0.95,
)

# ── XGBoost ────────────────────────────────────────────────────────────────────
XGBOOST_CONFIG = dict(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
    reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1,
)

# ── LSTM ───────────────────────────────────────────────────────────────────────
LSTM_CONFIG = dict(
    look_back=12, units_1=64, units_2=32, dropout=0.2,
    epochs=100, batch_size=16, patience=15, validation_split=0.1,
)

# ── Feature engineering ────────────────────────────────────────────────────────
LAG_WEEKS       = [1, 2, 4, 8, 12]
ROLLING_WINDOWS = [4, 8, 12]

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FILE  = LOGS_DIR / "pipeline.log"

# ── Registry ───────────────────────────────────────────────────────────────────
BEST_MODEL_REGISTRY  = MODELS_DIR / "best_model_registry.json"
METRICS_SUMMARY_CSV  = METRICS_DIR / "summary.csv"
