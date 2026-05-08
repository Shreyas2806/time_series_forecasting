"""Rolling Walk-Forward Backtesting — industry-standard time series validation."""
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import FORECAST_HORIZON, METRICS_DIR, VALIDATION_WEEKS
from src.utils import setup_logger, save_json

logger = setup_logger(__name__)

BACKTEST_RESULTS_PATH = METRICS_DIR / "backtest_results.csv"


class RollingBacktester:
    """
    Walk-forward validation across N rolling windows.
    For each window:
      - Train on all data up to cutoff
      - Predict next FORECAST_HORIZON weeks
      - Compute MAE / RMSE / MAPE vs actuals
    """

    def __init__(self, n_splits: int = 5):
        self.n_splits = n_splits
        self.results: List[Dict] = []

    def backtest_model(self, state: str, series: pd.Series,
                       model_name: str, trainer) -> pd.DataFrame:
        """Run walk-forward backtest for one model on one state."""
        n = len(series)
        # Minimum train size = 70% of series
        min_train = max(int(n * 0.6), FORECAST_HORIZON * 3)
        step      = max((n - min_train - FORECAST_HORIZON) // self.n_splits, 1)

        records = []
        for fold in range(self.n_splits):
            cutoff   = min_train + fold * step
            if cutoff + FORECAST_HORIZON > n:
                break
            train    = series.iloc[:cutoff]
            actual   = series.iloc[cutoff: cutoff + FORECAST_HORIZON].values

            try:
                fc_df  = trainer.forecast(state, train)
                preds  = fc_df["forecast"].values.astype(float)[:FORECAST_HORIZON]
                # Pad if shorter
                if len(preds) < len(actual):
                    preds = np.pad(preds, (0, len(actual) - len(preds)),
                                   constant_values=preds[-1])
                m = _metrics(actual, preds)
                records.append({
                    "state": state, "model": model_name, "fold": fold + 1,
                    "train_end": str(train.index[-1].date()),
                    **m
                })
                logger.info(f"  {state} | {model_name} | fold {fold+1} | "
                            f"RMSE={m['RMSE']:.2f}")
            except Exception as e:
                logger.warning(f"  {state} | {model_name} | fold {fold+1}: FAILED – {e}")

        return pd.DataFrame(records)

    def run_all(self, state_data: Dict[str, pd.Series],
                arima_trainer, xgboost_trainer, lstm_trainer) -> pd.DataFrame:
        """Backtest all models on all states."""
        all_records = []
        trainers = {
            "ARIMA":   arima_trainer,
            "XGBoost": xgboost_trainer,
            "LSTM":    lstm_trainer,
        }
        for state, series in state_data.items():
            logger.info(f"\n[Backtest] State: {state}")
            for model_name, trainer in trainers.items():
                df = self.backtest_model(state, series, model_name, trainer)
                all_records.append(df)

        full_df = pd.concat(all_records, ignore_index=True)
        self._save_and_print(full_df)
        return full_df

    def _save_and_print(self, df: pd.DataFrame) -> None:
        df.to_csv(BACKTEST_RESULTS_PATH, index=False)
        logger.info(f"[Backtest] Results saved -> {BACKTEST_RESULTS_PATH}")

        # Summary: mean ± std per model
        summary = df.groupby("model").agg(
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
            MAPE_mean=("MAPE", "mean"), MAPE_std=("MAPE", "std"),
        ).round(2)

        print("\n" + "=" * 70)
        print("  ROLLING BACKTEST SUMMARY  (mean ± std across folds & states)")
        print("=" * 70)
        print(summary.to_string())
        print("=" * 70 + "\n")


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict:
    actual    = actual.astype(float)
    predicted = predicted.astype(float)
    mae  = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mask = actual != 0
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) /
                                 actual[mask])) * 100) if mask.any() else 0.0
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 2)}
