"""Simple seasonal naive baseline: same hour one week ago."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster


class SeasonalNaiveForecaster(BaseForecaster):
    """Predicts tomorrow's hourly rentals using the exact count from 7 days earlier."""

    name = "Seasonal Naive (Last Week)"

    def fit(self, train_df: pd.DataFrame) -> None:
        # Pure lookup baseline; no learned parameters needed.
        return None

    def predict_day(self, day_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        # Fall back to two weeks ago or the 28-day same-hour mean only when a past slot was missing.
        raw = (
            day_df["cnt_lag_168"]
            .fillna(day_df["cnt_lag_336"])
            .fillna(day_df["rolling_28d_same_hour_mean"])
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        clipped = np.maximum(0.0, raw)
        return raw, clipped
