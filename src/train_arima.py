"""ARIMA/SARIMA Trainer using pmdarima auto_arima."""
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import ARIMA_CONFIG, FORECAST_HORIZON, SAVED_MODELS_DIR, VALIDATION_WEEKS
from src.utils import setup_logger, save_json

logger = setup_logger(__name__)


class ARIMATrainer:
    """Fits SARIMA per state using pmdarima's auto_arima."""

    MODEL_NAME = "ARIMA"

    def __init__(self):
        self.models: Dict[str, object] = {}

    # ── public ────────────────────────────────────────────────────────────────
    def train(self, state: str, series: pd.Series) -> Dict:
        """Train on train split, return val metrics dict."""
        try:
            import pmdarima as pm
        except ImportError:
            raise ImportError("pmdarima not installed. Run: pip install pmdarima")

        train, _ = self._split(series)
        logger.info(f"[ARIMA] Training {state} on {len(train)} weeks …")

        model = pm.auto_arima(train.values, **ARIMA_CONFIG)
        self.models[state] = model

        # Save
        path = SAVED_MODELS_DIR / f"arima_{state.replace(' ', '_')}.pkl"
        with open(path, "wb") as f:
            pickle.dump(model, f)
        logger.info(f"[ARIMA] {state} saved → {path}")

        return {"state": state, "model": self.MODEL_NAME,
                "order": str(model.order), "seasonal_order": str(model.seasonal_order)}

    def validate(self, state: str, series: pd.Series) -> Dict:
        """Return MAE/RMSE/MAPE on the held-out validation set."""
        model = self._load(state)
        _, val = self._split(series)
        preds = model.predict(n_periods=len(val))
        return _metrics(val.values, preds, state, self.MODEL_NAME)

    def forecast(self, state: str, series: pd.Series) -> pd.DataFrame:
        """Return 8-week forecast using the saved trained model (no refit)."""
        model = self._load(state)
        # Use saved model directly — update with recent data via update() if available
        try:
            model.update(series.values[-8:])  # fast incremental update, not full refit
        except Exception:
            pass  # use model as-is

        fc, conf = model.predict(n_periods=FORECAST_HORIZON, return_conf_int=True, alpha=0.05)
        last_date = series.index[-1]
        dates = pd.date_range(start=last_date + pd.DateOffset(weeks=1),
                              periods=FORECAST_HORIZON, freq="W-MON")
        return pd.DataFrame({
            "date":     dates.strftime("%Y-%m-%d"),
            "forecast": np.maximum(fc, 0).round(2),
            "lower_ci": np.maximum(conf[:, 0], 0).round(2),
            "upper_ci": conf[:, 1].round(2),
        })

    # ── private ───────────────────────────────────────────────────────────────
    def _split(self, series: pd.Series):
        return series.iloc[:-VALIDATION_WEEKS], series.iloc[-VALIDATION_WEEKS:]

    def _load(self, state: str):
        if state in self.models:
            return self.models[state]
        path = SAVED_MODELS_DIR / f"arima_{state.replace(' ', '_')}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"No ARIMA model for {state}. Run train first.")
        with open(path, "rb") as f:
            model = pickle.load(f)
        self.models[state] = model
        return model


# ── shared metric helper ──────────────────────────────────────────────────────
def _metrics(actual: np.ndarray, predicted: np.ndarray,
             state: str, model: str) -> Dict:
    actual    = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    mae  = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mask = actual != 0
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100) if mask.any() else 0.0
    return {"state": state, "model": model, "MAE": round(mae, 4),
            "RMSE": round(rmse, 4), "MAPE": round(mape, 4)}
