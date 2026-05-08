"""
Pre-compute all forecasts and save to disk so the dashboard loads instantly.
Run once after training: python precompute_forecasts.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader      import DataLoader
from src.preprocessing    import Preprocessor
from src.forecasting      import ForecastingEngine
from src.anomaly_detection import AnomalyDetector
from src.explainability   import ForecastExplainer
from src.utils            import setup_logger

logger = setup_logger("precompute")

CACHE_DIR = Path("models") / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def main():
    logger.info("Loading data ...")
    state_data = Preprocessor().process(DataLoader().load())

    # ── Forecasts ──────────────────────────────────────────────────────────────
    logger.info("Pre-computing forecasts ...")
    engine = ForecastingEngine()
    engine.load_registry()

    all_forecasts = {}
    for state, series in state_data.items():
        logger.info(f"  Forecasting {state} ...")
        try:
            result = engine.forecast_state(state, series)
            all_forecasts[state] = result
        except Exception as e:
            logger.warning(f"  {state} failed: {e}")
            all_forecasts[state] = {"error": str(e)}

    with open(CACHE_DIR / "all_forecasts.json", "w") as f:
        json.dump(all_forecasts, f, indent=2, default=str)
    logger.info("Forecasts cached -> models/cache/all_forecasts.json")

    # ── Anomalies ──────────────────────────────────────────────────────────────
    logger.info("Pre-computing anomalies ...")
    detector = AnomalyDetector()
    all_anomalies = {}
    for state, series in state_data.items():
        try:
            summary = detector.get_anomaly_summary(state, series)
            all_anomalies[state] = summary
        except Exception as e:
            all_anomalies[state] = []

    with open(CACHE_DIR / "all_anomalies.json", "w") as f:
        json.dump(all_anomalies, f, indent=2, default=str)
    logger.info("Anomalies cached -> models/cache/all_anomalies.json")

    # ── SHAP ───────────────────────────────────────────────────────────────────
    logger.info("Pre-computing SHAP explanations ...")
    explainer = ForecastExplainer()
    all_shap = {}
    for state, series in state_data.items():
        try:
            all_shap[state] = explainer.explain(state, series, top_n=12)
        except Exception as e:
            logger.warning(f"  SHAP {state}: {e}")
            all_shap[state] = []

    with open(CACHE_DIR / "all_shap.json", "w") as f:
        json.dump(all_shap, f, indent=2, default=str)
    logger.info("SHAP cached -> models/cache/all_shap.json")

    logger.info("\n[DONE] All data pre-computed. Dashboard will now load instantly.")

if __name__ == "__main__":
    main()
