"""Preprocessor: cleans raw data and resamples to weekly frequency."""
from typing import Dict

import numpy as np
import pandas as pd

from src.config import DATE_COL, STATE_COL, SALES_COL, RESAMPLE_FREQ
from src.utils import setup_logger

logger = setup_logger(__name__)


class Preprocessor:
    """
    Per-state pipeline:
      1. Remove duplicates
      2. Fill date gaps
      3. Impute missing sales (ffill → bfill → median)
      4. Clip IQR outliers
      5. Resample daily → weekly sum
    """

    def __init__(self, iqr_multiplier: float = 3.0):
        self.iqr_multiplier = iqr_multiplier

    def process(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Return dict of {state_name: weekly_sales_Series}."""
        result: Dict[str, pd.Series] = {}
        for state in sorted(df[STATE_COL].unique()):
            logger.info(f"Preprocessing → {state}")
            sub = df[df[STATE_COL] == state][[DATE_COL, SALES_COL]].copy()
            weekly = self._process_one(sub, state)
            result[state] = weekly
            logger.info(f"  {state}: {len(weekly)} weekly points")
        return result

    # ── private ───────────────────────────────────────────────────────────────
    def _process_one(self, df: pd.DataFrame, state: str) -> pd.Series:
        df = df.drop_duplicates(subset=[DATE_COL]).set_index(DATE_COL).sort_index()
        series = df[SALES_COL]

        # Fill date gaps
        full = pd.date_range(series.index.min(), series.index.max(), freq="D")
        series = series.reindex(full)

        # Impute
        n_miss = series.isna().sum()
        if n_miss:
            series = series.ffill().bfill()
            if series.isna().any():
                series = series.fillna(series.median())
            logger.debug(f"  {state}: imputed {n_miss} missing days")

        # Clip outliers
        series = self._clip_iqr(series, state)

        # Weekly resample
        weekly = series.resample(RESAMPLE_FREQ).sum().dropna()
        return weekly

    def _clip_iqr(self, s: pd.Series, state: str) -> pd.Series:
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - self.iqr_multiplier * iqr, q3 + self.iqr_multiplier * iqr
        clipped = s.clip(lo, hi)
        n = (s != clipped).sum()
        if n:
            logger.debug(f"  {state}: clipped {n} outliers")
        return clipped
