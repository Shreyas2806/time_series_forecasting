"""FastAPI REST interface for the Time Series Forecasting Pipeline."""
import os
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.config import BEST_MODEL_REGISTRY, DATASET_PATH, STATES
from src.data_loader import DataLoader
from src.preprocessing import Preprocessor
from src.forecasting import ForecastingEngine
from src.utils import setup_logger

logger = setup_logger(__name__)

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Time Series Sales Forecasting API",
    description=(
        "Production-ready API providing 8-week sales forecasts per Indian state. "
        "Models: ARIMA, Prophet, XGBoost, LSTM."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared state ──────────────────────────────────────────────────────────────
_state_data: Dict[str, pd.Series] = {}
_engine = ForecastingEngine()


def _load_data() -> Dict[str, pd.Series]:
    global _state_data
    if _state_data:
        return _state_data
    loader = DataLoader()
    df = loader.load()
    prep = Preprocessor()
    _state_data = prep.process(df)
    return _state_data


# ── Pydantic models ───────────────────────────────────────────────────────────
class ForecastPoint(BaseModel):
    date: str
    forecast: float
    lower_ci: Optional[float] = None
    upper_ci: Optional[float] = None


class ForecastResponse(BaseModel):
    state: str
    model_used: str
    horizon: str
    forecast: List[dict]


class HealthResponse(BaseModel):
    status: str
    version: str
    available_states: List[str]
    registry_loaded: bool


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Health check – returns API status and available states."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        available_states=STATES,
        registry_loaded=BEST_MODEL_REGISTRY.exists(),
    )


@app.get("/states", tags=["Info"])
def list_states():
    """List all supported Indian states."""
    return {"states": STATES}


@app.get("/forecast/{state}", response_model=ForecastResponse, tags=["Forecast"])
def forecast_state(state: str):
    """
    Return an 8-week sales forecast for the given state.

    - **state**: Indian state name (e.g. `Karnataka`, `Maharashtra`)
    """
    # Normalise input
    state = state.strip().title()
    if state not in STATES:
        raise HTTPException(
            status_code=404,
            detail=f"State '{state}' not found. Available: {STATES}",
        )

    if not BEST_MODEL_REGISTRY.exists():
        raise HTTPException(
            status_code=503,
            detail="Models not trained yet. POST /retrain to trigger training.",
        )

    try:
        data = _load_data()
        if state not in data:
            raise HTTPException(status_code=404,
                                detail=f"No data for state: {state}")
        result = _engine.forecast_state(state, data[state])
        return JSONResponse(content=result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Forecast error for {state}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/forecast_all", tags=["Forecast"])
def forecast_all():
    """Return 8-week forecasts for all states."""
    if not BEST_MODEL_REGISTRY.exists():
        raise HTTPException(
            status_code=503,
            detail="Models not trained. POST /retrain first.",
        )
    try:
        data = _load_data()
        results = _engine.forecast_all(data)
        return JSONResponse(content=results)
    except Exception as e:
        logger.error(f"Forecast all error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics", tags=["Info"])
def get_metrics():
    """Return saved model metrics summary."""
    from src.config import METRICS_SUMMARY_CSV
    if not METRICS_SUMMARY_CSV.exists():
        raise HTTPException(status_code=404,
                            detail="No metrics found. Run training first.")
    import pandas as pd
    df = pd.read_csv(METRICS_SUMMARY_CSV)
    return JSONResponse(content=df.to_dict(orient="records"))


@app.get("/anomalies/{state}", tags=["Analytics"])
def get_anomalies(state: str):
    """Return anomaly-flagged weeks for the given state."""
    state = state.strip().title()
    if state not in STATES:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found.")
    try:
        from src.anomaly_detection import AnomalyDetector
        data = _load_data()
        summary = AnomalyDetector().get_anomaly_summary(state, data[state])
        return JSONResponse(content={"state": state, "anomalies": summary})
    except Exception as e:
        logger.error(f"Anomaly error for {state}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/explain/{state}", tags=["Analytics"])
def explain_forecast(state: str):
    """Return SHAP feature importances for the XGBoost model of the given state."""
    state = state.strip().title()
    if state not in STATES:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found.")
    try:
        from src.explainability import ForecastExplainer
        data = _load_data()
        features = ForecastExplainer().explain(state, data[state], top_n=12)
        return JSONResponse(content={"state": state, "features": features})
    except Exception as e:
        logger.error(f"SHAP error for {state}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _run_pipeline():
    """Full pipeline: load → preprocess → train → evaluate → select."""
    import subprocess, sys
    try:
        subprocess.run([sys.executable, "main.py", "train"], check=True)
        logger.info("Retrain pipeline completed successfully.")
    except Exception as e:
        logger.error(f"Retrain pipeline failed: {e}")

