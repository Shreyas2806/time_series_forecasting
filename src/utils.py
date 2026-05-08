"""Utility functions: logging, serialisation, and plot helpers."""
import json
import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from src.config import LOG_FILE, LOG_LEVEL, PLOTS_DIR

# ── Logging ────────────────────────────────────────────────────────────────────
def setup_logger(name: str = "forecasting") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger

logger = setup_logger()

# ── Serialisation ──────────────────────────────────────────────────────────────
def save_artifact(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.debug(f"Saved → {path}")

def load_artifact(path: Path) -> Any:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")
    return joblib.load(path)

def save_json(data: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# ── Plots ─────────────────────────────────────────────────────────────────────
PALETTE = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]

def plot_actual_vs_predicted(actual: pd.Series, predicted: pd.Series,
                              state: str, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(actual.index, actual.values, label="Actual", color=PALETTE[0], lw=2)
    ax.plot(predicted.index, predicted.values, label=f"Predicted ({model_name})",
            color=PALETTE[1], lw=2, ls="--")
    ax.set_title(f"{state} — Actual vs Predicted ({model_name})", fontsize=13)
    ax.set_xlabel("Date"); ax.set_ylabel("Sales"); ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate(); plt.tight_layout()
    path = PLOTS_DIR / f"{state}_{model_name}_actual_vs_pred.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Plot saved → {path}")

def plot_forecast_horizon(history: pd.Series, forecast: pd.DataFrame,
                           state: str, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 5))
    hist_show = history.iloc[-52:]
    ax.plot(hist_show.index, hist_show.values, label="History", color=PALETTE[0], lw=2)
    fc_dates  = pd.to_datetime(forecast["date"])
    fc_values = forecast["forecast"].astype(float)
    ax.plot(fc_dates, fc_values, label="8-Week Forecast", color=PALETTE[1],
            lw=2, ls="--", marker="o")
    if "lower_ci" in forecast.columns:
        ax.fill_between(fc_dates, forecast["lower_ci"].astype(float),
                        forecast["upper_ci"].astype(float),
                        alpha=0.2, color=PALETTE[1], label="95% CI")
    ax.axvline(x=hist_show.index[-1], color="gray", ls=":", lw=1.5)
    ax.set_title(f"{state} — 8-Week Forecast ({model_name})", fontsize=13)
    ax.set_xlabel("Date"); ax.set_ylabel("Weekly Sales"); ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate(); plt.tight_layout()
    path = PLOTS_DIR / f"{state}_{model_name}_forecast.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Forecast plot saved → {path}")

def plot_model_comparison(metrics_df: pd.DataFrame, state: str) -> None:
    metrics_list = [c for c in ["MAE", "RMSE", "MAPE"] if c in metrics_df.columns]
    fig, axes = plt.subplots(1, len(metrics_list), figsize=(5 * len(metrics_list), 5))
    if len(metrics_list) == 1:
        axes = [axes]
    for ax, metric in zip(axes, metrics_list):
        bars = ax.bar(metrics_df["model"], metrics_df[metric],
                      color=PALETTE[:len(metrics_df)], edgecolor="white")
        ax.set_title(metric, fontsize=12); ax.set_xlabel("Model")
        for bar, val in zip(bars, metrics_df[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle(f"{state} — Model Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = PLOTS_DIR / f"{state}_model_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Comparison plot saved → {path}")
