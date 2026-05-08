"""Anomaly Detection on weekly sales using Isolation Forest + Z-score."""
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from src.config import METRICS_DIR, PLOTS_DIR
from src.utils import setup_logger
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

logger = setup_logger(__name__)
ANOMALY_RESULTS_PATH = METRICS_DIR / "anomaly_flags.json"


class AnomalyDetector:
    def __init__(self, contamination: float = 0.05, zscore_thresh: float = 2.5):
        self.contamination = contamination
        self.zscore_thresh = zscore_thresh

    def detect(self, state: str, series: pd.Series) -> pd.DataFrame:
        df = pd.DataFrame({"sales": series.values}, index=series.index)
        roll_mean = series.rolling(8, min_periods=4).mean()
        roll_std  = series.rolling(8, min_periods=4).std().replace(0, 1)
        residuals = series - roll_mean
        z_scores  = residuals / roll_std
        feat = np.column_stack([series.values, residuals.fillna(0).values, z_scores.fillna(0).values])
        iso = IsolationForest(contamination=self.contamination, random_state=42, n_estimators=100)
        iso_labels = iso.fit_predict(feat)
        iso_scores = iso.decision_function(feat)
        df["rolling_mean"] = roll_mean.values
        df["residual"]     = residuals.values
        df["z_score"]      = z_scores.values
        df["iso_score"]    = iso_scores
        df["iso_flag"]     = (iso_labels == -1)
        df["z_flag"]       = z_scores.abs() > self.zscore_thresh
        df["is_anomaly"]   = df["iso_flag"] | df["z_flag"]
        df["state"]        = state
        logger.info(f"[Anomaly] {state}: {df['is_anomaly'].sum()} anomalous weeks detected")
        self._save_plot(state, df)
        return df

    def detect_all(self, state_data: Dict[str, pd.Series]) -> Dict[str, pd.DataFrame]:
        results = {}
        all_flags = []
        for state, series in state_data.items():
            df = self.detect(state, series)
            results[state] = df
            flagged = df[df["is_anomaly"]].copy()
            flagged["date"] = flagged.index.strftime("%Y-%m-%d")
            all_flags.append(flagged[["state","date","sales","z_score","iso_score","is_anomaly"]])
        if all_flags:
            import json
            combined = pd.concat(all_flags).reset_index(drop=True)
            combined.to_json(ANOMALY_RESULTS_PATH, orient="records", indent=2)
            logger.info(f"[Anomaly] Flags saved -> {ANOMALY_RESULTS_PATH}")
        return results

    def get_anomaly_summary(self, state: str, series: pd.Series) -> List[Dict]:
        df = self.detect(state, series)
        flagged = df[df["is_anomaly"]]
        return [{"date": str(idx.date()), "sales": round(float(r["sales"]),2),
                 "z_score": round(float(r["z_score"]),3),
                 "iso_score": round(float(r["iso_score"]),4),
                 "severity": "HIGH" if abs(r["z_score"]) > 3.5 else "MEDIUM"}
                for idx, r in flagged.iterrows()]

    def _save_plot(self, state: str, df: pd.DataFrame) -> None:
        try:
            fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
            axes[0].plot(df.index, df["sales"], color="#2196F3", lw=1.5, label="Sales")
            axes[0].plot(df.index, df["rolling_mean"], color="#FF9800", lw=1, ls="--", label="8w Mean")
            anomalies = df[df["is_anomaly"]]
            axes[0].scatter(anomalies.index, anomalies["sales"], color="#F44336", zorder=5, s=60, label="Anomaly")
            axes[0].set_title(f"{state} - Sales Anomaly Detection", fontsize=13)
            axes[0].set_ylabel("Weekly Sales"); axes[0].legend()
            axes[1].bar(df.index, df["z_score"].fillna(0),
                        color=["#F44336" if f else "#90CAF9" for f in df["is_anomaly"]], width=5)
            axes[1].axhline(self.zscore_thresh, color="red", ls="--", lw=1)
            axes[1].axhline(-self.zscore_thresh, color="red", ls="--", lw=1)
            axes[1].set_ylabel("Z-Score"); axes[1].set_xlabel("Date")
            axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
            fig.autofmt_xdate(); plt.tight_layout()
            fig.savefig(PLOTS_DIR / f"{state}_anomalies.png", dpi=150)
            plt.close(fig)
        except Exception as e:
            logger.warning(f"[Anomaly] Plot failed: {e}")
