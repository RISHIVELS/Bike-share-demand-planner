"""Shared forecaster interface for rolling 24-hour-ahead evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    """Contract every model must satisfy for true daily rolling backtesting."""

    name: str = "base"

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> None:
        """Fit on strictly observed historical rows strictly prior to target day D."""

    @abstractmethod
    def predict_day(self, day_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw_predictions, non_negative_clipped_predictions) for 24 hours of day D."""

    def update_with_day(self, day_df: pd.DataFrame) -> None:
        """Optional hook for warm-started sequence models when day D becomes observed."""
        return None
