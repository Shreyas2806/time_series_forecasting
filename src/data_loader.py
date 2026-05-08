"""DataLoader: reads the Excel dataset and validates schema."""
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import DATASET_PATH, DATE_COL, STATE_COL, SALES_COL
from src.utils import setup_logger

logger = setup_logger(__name__)

_DATE_CANDIDATES  = ["date", "Date", "DATE", "week", "Week", "ds", "period"]
_STATE_CANDIDATES = ["state", "State", "STATE", "region", "Region"]
_SALES_CANDIDATES = ["sales", "Sales", "SALES", "revenue", "Revenue",
                     "value", "Value", "amount", "Amount", "y", "qty", "Qty"]


class DataLoader:
    """Reads an Excel / CSV file and returns a validated DataFrame."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else DATASET_PATH

    def load(self) -> pd.DataFrame:
        logger.info(f"Loading dataset from: {self.path}")
        df = self._read_file()
        df = self._detect_columns(df)
        df = self._validate(df)
        logger.info(
            f"Loaded {len(df):,} rows | States: {df[STATE_COL].nunique()} | "
            f"Range: {df[DATE_COL].min().date()} → {df[DATE_COL].max().date()}"
        )
        return df

    # ── helpers ───────────────────────────────────────────────────────────────
    def _read_file(self) -> pd.DataFrame:
        sfx = self.path.suffix.lower()
        if sfx in (".xlsx", ".xls"):
            return pd.read_excel(self.path, engine="openpyxl")
        elif sfx == ".csv":
            return pd.read_csv(self.path)
        raise ValueError(f"Unsupported format: {sfx}")

    def _detect_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        col_map = {}
        for col in df.columns:
            if col in _DATE_CANDIDATES and DATE_COL not in col_map.values():
                col_map[col] = DATE_COL
            elif col in _STATE_CANDIDATES and STATE_COL not in col_map.values():
                col_map[col] = STATE_COL
            elif col in _SALES_CANDIDATES and SALES_COL not in col_map.values():
                col_map[col] = SALES_COL
        if col_map:
            df = df.rename(columns=col_map)
            logger.debug(f"Column mapping: {col_map}")
        return df

    def _validate(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in [DATE_COL, STATE_COL, SALES_COL] if c not in df.columns]
        if missing:
            raise ValueError(
                f"Missing columns: {missing}. Available: {list(df.columns)}"
            )
        df[DATE_COL]  = pd.to_datetime(df[DATE_COL], infer_datetime_format=True)
        df[SALES_COL] = pd.to_numeric(df[SALES_COL], errors="coerce")
        n_null = df[DATE_COL].isna().sum()
        if n_null:
            logger.warning(f"Dropping {n_null} rows with null dates")
            df = df.dropna(subset=[DATE_COL])
        return df.reset_index(drop=True)
