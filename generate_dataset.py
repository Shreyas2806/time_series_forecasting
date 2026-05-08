"""
Synthetic dataset generator.
Produces realistic daily sales data for 10 Indian states spanning 3 years:
  - Upward trend + weekly + yearly seasonality + state-specific noise
  - Occasional spike events (festivals / sales seasons)
Output: data/dataset.xlsx
"""
import numpy as np
import pandas as pd
from pathlib import Path

from src.config import DATA_DIR, STATES

SEED       = 42
START_DATE = "2021-01-01"
END_DATE   = "2023-12-31"

# Per-state base sales and growth characteristics
STATE_PARAMS = {
    "Maharashtra":    {"base": 15000, "trend": 5.0,  "noise": 0.12},
    "Karnataka":      {"base": 11000, "trend": 6.0,  "noise": 0.10},
    "Tamil Nadu":     {"base": 10500, "trend": 4.5,  "noise": 0.11},
    "Delhi":          {"base": 13000, "trend": 5.5,  "noise": 0.13},
    "Gujarat":        {"base": 12000, "trend": 4.0,  "noise": 0.09},
    "Rajasthan":      {"base":  8000, "trend": 3.5,  "noise": 0.14},
    "Uttar Pradesh":  {"base":  9000, "trend": 4.0,  "noise": 0.13},
    "West Bengal":    {"base":  8500, "trend": 3.0,  "noise": 0.11},
    "Telangana":      {"base":  9500, "trend": 5.0,  "noise": 0.10},
    "Kerala":         {"base":  7500, "trend": 3.5,  "noise": 0.12},
}

# Indian festival approximate day-of-year windows (month, days)
FESTIVAL_WINDOWS = [
    (1,  1,  3),   # New Year
    (3, 20, 28),   # Holi
    (8, 10, 18),   # Independence Day / Raksha Bandhan
    (10,  5, 15),  # Navratri / Durga Puja
    (10, 20, 30),  # Diwali
    (12, 20, 31),  # Christmas / Year-end
]


def _festival_multiplier(date: pd.Timestamp) -> float:
    for month, d_start, d_end in FESTIVAL_WINDOWS:
        if date.month == month and d_start <= date.day <= d_end:
            return np.random.uniform(1.15, 1.40)
    return 1.0


def generate(output_path: Path = None) -> Path:
    np.random.seed(SEED)
    output_path = output_path or DATA_DIR / "dataset.xlsx"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    n     = len(dates)
    rows  = []

    for state in STATES:
        params = STATE_PARAMS[state]
        base, trend, noise_std = params["base"], params["trend"], params["noise"]

        for i, date in enumerate(dates):
            # Linear trend
            val = base + trend * i

            # Weekly seasonality (Mon high, Sun low)
            dow_factor = [1.10, 1.05, 1.02, 1.00, 1.08, 1.15, 0.85][date.dayofweek]
            val *= dow_factor

            # Yearly seasonality (Q4 boost, Q1 dip)
            month_factor = {1: 0.90, 2: 0.92, 3: 0.95, 4: 0.97,
                            5: 1.00, 6: 1.02, 7: 1.03, 8: 1.05,
                            9: 1.05, 10: 1.10, 11: 1.15, 12: 1.20}[date.month]
            val *= month_factor

            # Festival multiplier
            val *= _festival_multiplier(date)

            # Gaussian noise
            val *= np.random.normal(1.0, noise_std)

            rows.append({"Date": date.strftime("%Y-%m-%d"),
                         "State": state,
                         "Sales": max(0.0, round(val, 2))})

    df = pd.DataFrame(rows)
    df.to_excel(output_path, index=False, engine="openpyxl")
    print(f"[OK] Dataset generated -> {output_path}")
    print(f"  Rows: {len(df):,}  |  States: {df['State'].nunique()}  "
          f"|  Date range: {df['Date'].min()} -> {df['Date'].max()}")
    return output_path


if __name__ == "__main__":
    generate()
