"""SHAP Explainability for XGBoost forecasts."""
from typing import Dict, List
import numpy as np
import pandas as pd
from src.config import PLOTS_DIR, SAVED_MODELS_DIR
from src.feature_engineering import FeatureEngineer
from src.utils import setup_logger, load_artifact
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = setup_logger(__name__)


class ForecastExplainer:
    """Uses SHAP TreeExplainer on the trained XGBoost model."""

    def __init__(self):
        self.fe = FeatureEngineer()

    def explain(self, state: str, series: pd.Series, top_n: int = 10) -> List[Dict]:
        try:
            import shap
        except ImportError:
            raise ImportError("shap not installed. Run: pip install shap")

        model = self._load_xgb(state)
        X, _ = self.fe.get_xy(series)
        if X.empty:
            return []

        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)

        # Mean abs SHAP per feature
        mean_shap = np.abs(shap_values).mean(axis=0)
        feat_importance = pd.Series(mean_shap, index=X.columns).sort_values(ascending=False)

        # Last row = most recent prediction explanation
        last_shap = shap_values[-1]
        last_feat = pd.Series(last_shap, index=X.columns).sort_values(key=abs, ascending=False)

        self._save_bar_plot(state, feat_importance.head(top_n))

        return [
            {"feature": feat, "shap_value": round(float(val), 4),
             "direction": "increases_sales" if val > 0 else "decreases_sales"}
            for feat, val in last_feat.head(top_n).items()
        ]

    def explain_all(self, state_data: Dict[str, pd.Series]) -> Dict[str, List[Dict]]:
        results = {}
        for state, series in state_data.items():
            try:
                results[state] = self.explain(state, series)
                logger.info(f"[SHAP] {state} explained.")
            except Exception as e:
                logger.warning(f"[SHAP] {state} failed: {e}")
                results[state] = []
        return results

    def _load_xgb(self, state: str):
        path = SAVED_MODELS_DIR / f"xgboost_{state.replace(' ', '_')}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"No XGBoost model for {state}")
        return load_artifact(path)

    def _save_bar_plot(self, state: str, importance: pd.Series) -> None:
        try:
            fig, ax = plt.subplots(figsize=(9, 5))
            colors = ["#2196F3" if v > 0 else "#F44336" for v in importance.values]
            bars = ax.barh(importance.index[::-1], importance.values[::-1], color="#2196F3")
            ax.set_title(f"{state} - SHAP Feature Importance (XGBoost)", fontsize=12)
            ax.set_xlabel("Mean |SHAP Value|")
            plt.tight_layout()
            path = PLOTS_DIR / f"{state}_shap_importance.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            logger.info(f"[SHAP] Plot saved -> {path}")
        except Exception as e:
            logger.warning(f"[SHAP] Plot failed: {e}")
