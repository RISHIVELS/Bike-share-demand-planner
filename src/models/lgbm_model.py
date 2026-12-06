"""LightGBM hourly forecaster with exact raw-unit TreeSHAP support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from src.config import SEED
from src.features import get_feature_columns
from src.models.base import BaseForecaster


class LightGBMForecaster(BaseForecaster):
    """Leaf-wise gradient boosted trees predicting hourly bike rentals in raw units."""

    name = "Tuned LightGBM"

    def __init__(
        self,
        lag_mode: str = "extended",
        history_days: int | None = None,
        max_depth: int = 6,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        learning_rate: float = 0.05,
        n_estimators: int = 350,
        objective: str = "regression",
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_alpha: float = 0.5,
        reg_lambda: float = 1.0,
        name: str | None = None,
    ) -> None:
        self.lag_mode = lag_mode
        self.history_days = history_days
        self.feature_cols = get_feature_columns(lag_mode)
        self.params: dict[str, Any] = {
            "objective": objective,
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "min_child_samples": min_child_samples,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "subsample": subsample,
            "subsample_freq": 1,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "random_state": SEED,
            "n_jobs": -1,
            "verbose": -1,
        }
        if name is not None:
            self.name = name
        self.model: lgb.LGBMRegressor | None = None

    def fit(self, train_df: pd.DataFrame) -> None:
        df = train_df[train_df["is_observed"]].copy()
        if self.history_days is not None and not df.empty:
            cutoff = df.index.max() - pd.Timedelta(days=self.history_days)
            df = df[df.index >= cutoff]

        X = df[self.feature_cols]
        y = df["cnt"].to_numpy(dtype=float)

        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(X, y)

    def predict_day(self, day_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Model must be fitted before calling predict_day.")
        X = day_df[self.feature_cols]
        raw = self.model.predict(X).astype(float)
        return raw, np.maximum(0.0, raw)

    def explain_rows(self, rows_df: pd.DataFrame) -> tuple[np.ndarray, float]:
        """Return (shap_matrix [n_rows, n_features], expected_base_value) in raw bike units."""
        if self.model is None:
            raise RuntimeError("Model must be fitted before extracting SHAP values.")
        explainer = shap.TreeExplainer(self.model)
        X = rows_df[self.feature_cols]
        shap_vals = np.asarray(explainer.shap_values(X), dtype=float)
        expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        return shap_vals, expected

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "feature_cols": self.feature_cols,
                "lag_mode": self.lag_mode,
                "history_days": self.history_days,
                "params": self.params,
                "name": self.name,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> LightGBMForecaster:
        payload = joblib.load(path)
        obj = cls(
            lag_mode=payload["lag_mode"],
            history_days=payload["history_days"],
            name=payload["name"],
        )
        obj.feature_cols = payload["feature_cols"]
        obj.params = payload["params"]
        obj.model = payload["model"]
        return obj
