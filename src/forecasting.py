"""ForecastingEngine: unified forecast() interface dispatching to best model."""
from typing import Dict

import pandas as pd

from src.config import FORECAST_HORIZON
from src.model_selection import ModelSelector
from src.train_arima   import ARIMATrainer
from src.train_prophet import ProphetTrainer
from src.train_xgboost import XGBoostTrainer
from src.train_lstm    import LSTMTrainer
from src.utils import setup_logger

logger = setup_logger(__name__)


class ForecastingEngine:
    """
    Loads the best-model registry and dispatches forecast() to the
    appropriate trainer for each state.
    """

    def __init__(self):
        self.registry: Dict[str, str] = {}
        self._trainers = {
            "ARIMA":   ARIMATrainer(),
            "Prophet": ProphetTrainer(),
            "XGBoost": XGBoostTrainer(),
            "LSTM":    LSTMTrainer(),
        }

    def load_registry(self):
        self.registry = ModelSelector.load_registry()
        logger.info(f"Loaded best-model registry: {self.registry}")

    def forecast_state(self, state: str, series: pd.Series) -> Dict:
        """Return structured forecast dict for one state."""
        if not self.registry:
            self.load_registry()

        model_name = self.registry.get(state)
        if model_name is None:
            raise ValueError(f"State '{state}' not found in registry. "
                             f"Available: {list(self.registry.keys())}")

        logger.info(f"Forecasting {state} with {model_name} …")
        trainer = self._trainers[model_name]
        fc_df   = trainer.forecast(state, series)

        return {
            "state":      state,
            "model_used": model_name,
            "horizon":    f"{FORECAST_HORIZON} weeks",
            "forecast":   fc_df.to_dict(orient="records"),
        }

    def forecast_all(self, state_data: Dict[str, pd.Series]) -> Dict[str, Dict]:
        """Return forecast dict for all states."""
        if not self.registry:
            self.load_registry()
        results = {}
        for state, series in state_data.items():
            try:
                results[state] = self.forecast_state(state, series)
            except Exception as e:
                logger.error(f"Forecast failed for {state}: {e}")
                results[state] = {"state": state, "error": str(e)}
        return results
