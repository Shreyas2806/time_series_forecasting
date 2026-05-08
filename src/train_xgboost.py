"""XGBoost Trainer with recursive multi-step forecasting."""
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import (FORECAST_HORIZON, LAG_WEEKS, ROLLING_WINDOWS,
                         SAVED_MODELS_DIR, VALIDATION_WEEKS, XGBOOST_CONFIG)
from src.feature_engineering import FeatureEngineer
from src.utils import setup_logger, save_artifact, load_artifact

logger = setup_logger(__name__)


class XGBoostTrainer:
    MODEL_NAME = "XGBoost"

    def __init__(self):
        self.models: Dict[str, object] = {}
        self.fe = FeatureEngineer()

    # ── public ────────────────────────────────────────────────────────────────
    def train(self, state: str, series: pd.Series) -> Dict:
        from xgboost import XGBRegressor

        train, _ = self._split(series)
        logger.info(f"[XGBoost] Training {state} on {len(train)} weeks …")

        X, y = self.fe.get_xy(train)
        model = XGBRegressor(**XGBOOST_CONFIG)
        model.fit(X, y, eval_set=[(X, y)], verbose=False)

        self.models[state] = model
        path = SAVED_MODELS_DIR / f"xgboost_{state.replace(' ', '_')}.joblib"
        save_artifact(model, path)
        logger.info(f"[XGBoost] {state} saved → {path}")
        return {"state": state, "model": self.MODEL_NAME,
                "n_features": X.shape[1]}

    def validate(self, state: str, series: pd.Series) -> Dict:
        model = self._load(state)
        train, val = self._split(series)
        preds = self._recursive_forecast(model, train, len(val))
        return _metrics(val.values, preds, state, self.MODEL_NAME)

    def forecast(self, state: str, series: pd.Series) -> pd.DataFrame:
        """Refit on full series → recursive 8-week forecast."""
        from xgboost import XGBRegressor
        X, y = self.fe.get_xy(series)
        model = XGBRegressor(**XGBOOST_CONFIG)
        model.fit(X, y, verbose=False)

        preds = self._recursive_forecast(model, series, FORECAST_HORIZON)
        last_date = series.index[-1]
        dates = pd.date_range(start=last_date + pd.DateOffset(weeks=1),
                              periods=FORECAST_HORIZON, freq="W-MON")
        return pd.DataFrame({
            "date":     dates.strftime("%Y-%m-%d"),
            "forecast": np.maximum(preds, 0).round(2),
        })

    # ── private ───────────────────────────────────────────────────────────────
    def _split(self, series):
        return series.iloc[:-VALIDATION_WEEKS], series.iloc[-VALIDATION_WEEKS:]

    def _load(self, state: str):
        if state in self.models:
            return self.models[state]
        path = SAVED_MODELS_DIR / f"xgboost_{state.replace(' ', '_')}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"No XGBoost model for {state}.")
        m = load_artifact(path)
        self.models[state] = m
        return m

    def _recursive_forecast(self, model, history: pd.Series, n_steps: int) -> np.ndarray:
        """Recursive multi-step: predict 1 step, append, repeat."""
        series = history.copy()
        preds = []
        freq = series.index.freq or pd.tseries.frequencies.to_offset("W-MON")

        for _ in range(n_steps):
            feat_df = self.fe.build_features(series)
            feat_df = feat_df.dropna()
            if feat_df.empty:
                preds.append(series.iloc[-1])  # fallback
                continue

            last_row = feat_df.drop(columns=["Sales"], errors="ignore").iloc[[-1]]
            pred = float(model.predict(last_row)[0])
            preds.append(pred)

            # Append predicted value to history
            next_date = series.index[-1] + pd.DateOffset(weeks=1)
            new_row = pd.Series([pred], index=[next_date])
            series = pd.concat([series, new_row])

        return np.array(preds)


def _metrics(actual, predicted, state, model):
    actual    = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    mae  = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mask = actual != 0
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100) if mask.any() else 0.0
    return {"state": state, "model": model, "MAE": round(mae, 4),
            "RMSE": round(rmse, 4), "MAPE": round(mape, 4)}
