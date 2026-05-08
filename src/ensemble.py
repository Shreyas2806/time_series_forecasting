"""Ensemble Forecaster: learns optimal weights across ARIMA, XGBoost, LSTM."""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import (FORECAST_HORIZON, MODELS_DIR, SAVED_MODELS_DIR,
                         VALIDATION_WEEKS)
from src.train_arima   import ARIMATrainer
from src.train_xgboost import XGBoostTrainer
from src.train_lstm    import LSTMTrainer
from src.utils import setup_logger, save_json, load_json

logger = setup_logger(__name__)

ENSEMBLE_WEIGHTS_PATH = MODELS_DIR / "ensemble_weights.json"
BASE_MODELS = ["ARIMA", "XGBoost", "LSTM"]


class EnsembleForecaster:
    """
    Weighted ensemble of ARIMA + XGBoost + LSTM.
    Weights are optimised to minimise RMSE on the validation split.
    """

    def __init__(self):
        self.weights: Dict[str, Dict[str, float]] = {}   # {state: {model: weight}}
        self._trainers = {
            "ARIMA":   ARIMATrainer(),
            "XGBoost": XGBoostTrainer(),
            "LSTM":    LSTMTrainer(),
        }

    # ── public ────────────────────────────────────────────────────────────────
    def fit_weights(self, state: str, series: pd.Series) -> Dict[str, float]:
        """Learn optimal blend weights for one state."""
        train = series.iloc[:-VALIDATION_WEEKS]
        val   = series.iloc[-VALIDATION_WEEKS:]

        preds = {}
        for name, trainer in self._trainers.items():
            try:
                fc = trainer.validate(state, series)
                # Re-get actual val predictions (validate returns metrics, not preds)
                p  = self._get_val_preds(name, trainer, series)
                preds[name] = p
            except Exception as e:
                logger.warning(f"[Ensemble] {name} skipped for {state}: {e}")

        available = list(preds.keys())
        if len(available) < 2:
            # Fallback: equal weights on whatever is available
            w = {n: 1.0 / len(available) for n in available}
            self.weights[state] = w
            return w

        actual = val.values.astype(float)

        def objective(w):
            blend = sum(w[i] * preds[available[i]] for i in range(len(available)))
            return np.sqrt(np.mean((actual - blend) ** 2))

        n = len(available)
        x0 = np.ones(n) / n
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        bounds = [(0.0, 1.0)] * n

        result = minimize(objective, x0, method="SLSQP",
                          bounds=bounds, constraints=constraints)
        raw_w = result.x
        w_dict = {available[i]: round(float(raw_w[i]), 4) for i in range(n)}

        logger.info(f"[Ensemble] {state} weights: {w_dict}  "
                    f"(RMSE={objective(raw_w):.2f})")
        self.weights[state] = w_dict
        return w_dict

    def fit_all(self, state_data: Dict[str, pd.Series]) -> None:
        """Fit weights for all states and save registry."""
        for state, series in state_data.items():
            logger.info(f"[Ensemble] Optimising weights for {state} ...")
            self.fit_weights(state, series)
        save_json(self.weights, ENSEMBLE_WEIGHTS_PATH)
        logger.info(f"[Ensemble] Weights saved -> {ENSEMBLE_WEIGHTS_PATH}")

    def forecast(self, state: str, series: pd.Series) -> pd.DataFrame:
        """Return blended 8-week forecast DataFrame."""
        weights = self._get_weights(state)
        forecasts = {}
        for name, trainer in self._trainers.items():
            if name not in weights or weights[name] == 0:
                continue
            try:
                fc_df = trainer.forecast(state, series)
                forecasts[name] = fc_df["forecast"].values.astype(float)
                dates = fc_df["date"].values
            except Exception as e:
                logger.warning(f"[Ensemble] {name} forecast failed for {state}: {e}")

        if not forecasts:
            raise RuntimeError(f"No base models produced forecasts for {state}")

        # Weighted blend
        blend = np.zeros(FORECAST_HORIZON)
        total_w = 0.0
        for name, vals in forecasts.items():
            w = weights.get(name, 0.0)
            blend += w * vals
            total_w += w
        if total_w > 0:
            blend /= total_w

        return pd.DataFrame({
            "date":     dates,
            "forecast": np.maximum(blend, 0).round(2),
        })

    def get_weights(self, state: str) -> Dict[str, float]:
        return self._get_weights(state)

    # ── private ───────────────────────────────────────────────────────────────
    def _get_weights(self, state: str) -> Dict[str, float]:
        if state in self.weights:
            return self.weights[state]
        if ENSEMBLE_WEIGHTS_PATH.exists():
            all_w = load_json(ENSEMBLE_WEIGHTS_PATH)
            self.weights = all_w
            if state in all_w:
                return all_w[state]
        return {m: 1.0 / 3 for m in BASE_MODELS}  # equal fallback

    def _get_val_preds(self, name: str, trainer, series: pd.Series) -> np.ndarray:
        """Get raw validation predictions (not metrics) from each trainer."""
        train = series.iloc[:-VALIDATION_WEEKS]
        val   = series.iloc[-VALIDATION_WEEKS:]
        n     = len(val)

        if name == "ARIMA":
            model = trainer._load(list(series.index[:1].to_series())[0] if False else
                                   self._arima_model(trainer, series))
            preds, _ = model.predict(n_periods=n, return_conf_int=True)
            return preds
        elif name == "XGBoost":
            model = trainer._load(series.name if series.name else "")
            return trainer._recursive_forecast(model, train, n)
        elif name == "LSTM":
            model, scaler = trainer._load(series.name if series.name else "")
            raw = trainer._recursive_forecast(model, scaler, train, n)
            return scaler.inverse_transform(raw.reshape(-1, 1)).flatten()
        return np.full(n, series.mean())

    def _arima_model(self, trainer, series):
        # helper: just return first key
        return next(iter(trainer.models)) if trainer.models else ""
