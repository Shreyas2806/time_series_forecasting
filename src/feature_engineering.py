"""FeatureEngineer: lag, rolling, date, and holiday features (leakage-safe)."""
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import LAG_WEEKS, ROLLING_WINDOWS, SALES_COL
from src.utils import setup_logger

logger = setup_logger(__name__)

try:
    import holidays as holidays_lib
    _HOLIDAYS_OK = True
except ImportError:
    _HOLIDAYS_OK = False
    logger.warning("holidays library not installed – holiday feature will be 0")


class FeatureEngineer:
    """Build ML-ready feature matrix from a weekly sales Series."""

    def __init__(self, country: str = "IN"):
        self.country = country
        self._holiday_dates: set = set()
        self._build_holidays()

    def _build_holidays(self):
        if not _HOLIDAYS_OK:
            return
        try:
            for yr in range(2018, 2031):
                h = holidays_lib.country_holidays(self.country, years=yr)
                self._holiday_dates.update(h.keys())
        except Exception as e:
            logger.warning(f"Could not load holidays: {e}")

    # ── public API ────────────────────────────────────────────────────────────
    def build_features(self, series: pd.Series) -> pd.DataFrame:
        """
        Build full feature DataFrame from a weekly sales Series.
        All features reference only past values — no leakage.
        """
        # Preserve datetime index so date/holiday features work correctly
        df = pd.DataFrame({SALES_COL: series.values}, index=series.index)

        # Lag features
        for lag in LAG_WEEKS:
            df[f"lag_{lag}w"] = df[SALES_COL].shift(lag)

        # Rolling statistics (shift by 1 to prevent leakage)
        shifted = df[SALES_COL].shift(1)
        for w in ROLLING_WINDOWS:
            df[f"roll_mean_{w}w"] = shifted.rolling(w).mean()
            df[f"roll_std_{w}w"]  = shifted.rolling(w).std()
            df[f"roll_min_{w}w"]  = shifted.rolling(w).min()
            df[f"roll_max_{w}w"]  = shifted.rolling(w).max()

        # Date features — only works with DatetimeIndex
        try:
            idx = df.index
            df["week_of_year"]  = idx.isocalendar().week.astype(int)
            df["month"]         = idx.month
            df["quarter"]       = idx.quarter
            df["year"]          = idx.year
            df["is_year_start"] = (idx.month == 1).astype(int)
            df["is_year_end"]   = (idx.month == 12).astype(int)

            # Holiday flag — check if any holiday falls in the 7-day window
            df["is_holiday_week"] = [
                int(any(
                    (d + pd.Timedelta(days=i)).date() in self._holiday_dates
                    for i in range(7)
                ))
                for d in idx
            ]
        except Exception:
            # Fallback: zero-fill date features if index is not DatetimeIndex
            for col in ["week_of_year", "month", "quarter", "year",
                        "is_year_start", "is_year_end", "is_holiday_week"]:
                df[col] = 0

        return df

    def get_xy(self, series: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Return (X, y) with NaN rows dropped."""
        df = self.build_features(series)
        df = df.dropna()
        y = df.pop(SALES_COL)
        return df, y
