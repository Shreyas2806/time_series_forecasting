"""Prophet Trainer — fixed for prophet==1.1.5 compatibility."""
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.config import FORECAST_HORIZON, PROPHET_CONFIG, SAVED_MODELS_DIR, VALIDATION_WEEKS
from src.utils import setup_logger

logger = setup_logger(__name__)

# Remove interval_width from fit config (it goes to predict, not constructor)
_PROPHET_FIT_CONFIG = {k: v for k, v in PROPHET_CONFIG.items() if k != "interval_width"}


def _silence_prophet():
    import logging as _log
    _log.getLogger("prophet").setLevel(_log.WARNING)
    _log.getLogger("cmdstanpy").setLevel(_log.WARNING)
    _log.getLogger("pystan").setLevel(_log.WARNING)


def _build_model():
    from prophet import Prophet
    model = Prophet(**_PROPHET_FIT_CONFIG)
    try:
        model.add_country_holidays(country_name="IN")
    except Exception:
        pass
    return model


class ProphetTrainer:
    """Fits Facebook Prophet per state."""

    MODEL_NAME = "Prophet"

    def __init__(self):
        self.models: Dict[str, object] = {}

    # ── public ────────────────────────────────────────────────────────────────
    def train(self, state: str, series: pd.Series) -> Dict:
        _silence_prophet()
        train, _ = self._split(series)
        logger.info(f"[Prophet] Training {state} on {len(train)} weeks ...")

        model = _build_model()
        model.fit(self._to_prophet_df(train))
        self.models[state] = model

        # Serialize using Prophet's own to_json (avoids stan_backend pickle issue)
        path = SAVED_MODELS_DIR / f"prophet_{state.replace(' ', '_')}.json"
        try:
            from prophet.serialize import model_to_json
            with open(path, "w") as f:
                json.dump(model_to_json(model), f)
        except Exception as e:
            logger.warning(f"[Prophet] Could not serialize model for {state}: {e}")

        logger.info(f"[Prophet] {state} trained and saved -> {path}")
        return {"state": state, "model": self.MODEL_NAME}

    def validate(self, state: str, series: pd.Series) -> Dict:
        _silence_prophet()
        model = self._load_or_refit(state, series)
        _, val = self._split(series)
        future = model.make_future_dataframe(periods=VALIDATION_WEEKS, freq="W")
        fc = model.predict(future)
        preds = fc["yhat"].iloc[-VALIDATION_WEEKS:].values
        return _metrics(val.values, preds, state, self.MODEL_NAME)

    def forecast(self, state: str, series: pd.Series) -> pd.DataFrame:
        """Refit on full series and return 8-week forecast."""
        _silence_prophet()
        model = _build_model()
        model.fit(self._to_prophet_df(series))

        future = model.make_future_dataframe(periods=FORECAST_HORIZON, freq="W")
        fc = model.predict(future)
        fc_tail = fc.iloc[-FORECAST_HORIZON:]

        return pd.DataFrame({
            "date":     fc_tail["ds"].dt.strftime("%Y-%m-%d").values,
            "forecast": np.maximum(fc_tail["yhat"].values, 0).round(2),
            "lower_ci": np.maximum(fc_tail["yhat_lower"].values, 0).round(2),
            "upper_ci": fc_tail["yhat_upper"].values.round(2),
        })

    # ── private ───────────────────────────────────────────────────────────────
    def _split(self, series):
        return series.iloc[:-VALIDATION_WEEKS], series.iloc[-VALIDATION_WEEKS:]

    def _to_prophet_df(self, series: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({"ds": series.index, "y": series.values})

    def _load_or_refit(self, state: str, series: pd.Series):
        """Load from JSON if available, otherwise refit on train split."""
        if state in self.models:
            return self.models[state]
        path = SAVED_MODELS_DIR / f"prophet_{state.replace(' ', '_')}.json"
        if path.exists():
            try:
                from prophet.serialize import model_from_json
                with open(path, "r") as f:
                    model = model_from_json(json.load(f))
                self.models[state] = model
                return model
            except Exception as e:
                logger.warning(f"[Prophet] Could not load {state}: {e}. Refitting ...")
        # Fallback: refit
        train, _ = self._split(series)
        model = _build_model()
        model.fit(self._to_prophet_df(train))
        self.models[state] = model
        return model


def _metrics(actual, predicted, state, model):
    actual    = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    mae  = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mask = actual != 0
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100) if mask.any() else 0.0
    return {"state": state, "model": model, "MAE": round(mae, 4),
            "RMSE": round(rmse, 4), "MAPE": round(mape, 4)}
