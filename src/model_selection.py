"""ModelSelector: picks best model per state based on lowest RMSE."""
import pandas as pd
from typing import Dict

from src.config import BEST_MODEL_REGISTRY, METRICS_SUMMARY_CSV
from src.utils import setup_logger, save_json, load_json

logger = setup_logger(__name__)


class ModelSelector:
    """Reads metrics CSV and writes best_model_registry.json."""

    def select(self, metrics_df: pd.DataFrame = None) -> Dict[str, str]:
        """Return {state: best_model_name} and persist registry."""
        if metrics_df is None:
            if not METRICS_SUMMARY_CSV.exists():
                raise FileNotFoundError(
                    f"Metrics CSV not found: {METRICS_SUMMARY_CSV}. Run evaluate first."
                )
            metrics_df = pd.read_csv(METRICS_SUMMARY_CSV)

        registry: Dict[str, str] = {}
        for state, grp in metrics_df.groupby("state"):
            grp_valid = grp.dropna(subset=["RMSE"])
            if grp_valid.empty:
                logger.warning(f"No valid metrics for {state}, defaulting to ARIMA")
                registry[state] = "ARIMA"
                continue
            best_row = grp_valid.loc[grp_valid["RMSE"].idxmin()]
            best_model = best_row["model"]
            registry[state] = best_model
            logger.info(
                f"  {state:<18} → Best: {best_model:<10} "
                f"(RMSE={best_row['RMSE']:.2f})"
            )

        save_json(registry, BEST_MODEL_REGISTRY)
        logger.info(f"Best model registry saved → {BEST_MODEL_REGISTRY}")
        return registry

    @staticmethod
    def load_registry() -> Dict[str, str]:
        if not BEST_MODEL_REGISTRY.exists():
            raise FileNotFoundError(
                f"Registry not found: {BEST_MODEL_REGISTRY}. Run model selection first."
            )
        return load_json(BEST_MODEL_REGISTRY)
