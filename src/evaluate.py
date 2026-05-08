"""ModelEvaluator: runs validation for all models and produces metrics tables."""
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import METRICS_DIR, METRICS_SUMMARY_CSV
from src.utils import setup_logger, save_json

logger = setup_logger(__name__)


class ModelEvaluator:
    """Collects per-state metrics from all trainers and produces summary CSV."""

    def __init__(self):
        self.records: List[Dict] = []

    def add(self, metrics: Dict) -> None:
        """Append a single metrics dict (state, model, MAE, RMSE, MAPE)."""
        self.records.append(metrics)

    def evaluate_all(
        self,
        state_data: Dict[str, pd.Series],
        arima_trainer,
        prophet_trainer,
        xgboost_trainer,
        lstm_trainer,
    ) -> pd.DataFrame:
        """Run validation for every model × state and collect metrics."""
        trainers = {
            "ARIMA":   arima_trainer,
            "Prophet": prophet_trainer,
            "XGBoost": xgboost_trainer,
            "LSTM":    lstm_trainer,
        }
        for state, series in state_data.items():
            for model_name, trainer in trainers.items():
                logger.info(f"Evaluating {model_name} on {state} …")
                try:
                    m = trainer.validate(state, series)
                    self.add(m)
                    logger.info(
                        f"  {state} | {model_name:8s} → "
                        f"MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}  MAPE={m['MAPE']:.2f}%"
                    )
                except Exception as e:
                    logger.warning(f"  {state} | {model_name}: FAILED – {e}")
                    self.add({"state": state, "model": model_name,
                              "MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan})

        return self.summary()

    def summary(self) -> pd.DataFrame:
        df = pd.DataFrame(self.records)
        if df.empty:
            return df

        # Save per-state JSON metrics
        for state, grp in df.groupby("state"):
            path = METRICS_DIR / f"metrics_{state.replace(' ', '_')}.json"
            save_json(grp.to_dict(orient="records"), path)

        # Save summary CSV
        df.to_csv(METRICS_SUMMARY_CSV, index=False)
        logger.info(f"Metrics summary saved → {METRICS_SUMMARY_CSV}")

        # Print formatted table
        print("\n" + "=" * 65)
        print(f"{'STATE':<18} {'MODEL':<10} {'MAE':>9} {'RMSE':>9} {'MAPE%':>9}")
        print("=" * 65)
        for _, row in df.iterrows():
            print(
                f"{row.get('state',''):<18} {row.get('model',''):<10} "
                f"{row.get('MAE', float('nan')):>9.2f} "
                f"{row.get('RMSE', float('nan')):>9.2f} "
                f"{row.get('MAPE', float('nan')):>9.2f}"
            )
        print("=" * 65 + "\n")
        return df
