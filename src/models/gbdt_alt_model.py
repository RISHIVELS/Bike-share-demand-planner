"""Alternative GBDT forecasters (CatBoost symmetric trees and XGBoost) with TreeSHAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.config import SEED
from src.features import get_feature_columns
from src.models.base import BaseForecaster

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except ImportError:  # pragma: no cover - optional dependency
    CatBoostRegressor = None
    HAS_CATBOOST = False


class CatBoostForecaster(BaseForecaster):
    """Symmetric-tree gradient boosting; strong regularizer on hour x weather interactions."""

    name = "CatBoost (Symmetric Trees)"

    def __init__(
        self,
        lag_mode: str = "extended",
        history_days: int | None = None,
        depth: int = 6,
        learning_rate: float = 0.05,
        iterations: int = 450,
        l2_leaf_reg: float = 3.0,
    ) -> None:
        if not HAS_CATBOOST:
            raise ImportError("catboost is not installed.")
        self.lag_mode = lag_mode
        self.history_days = history_days
        self.feature_cols = get_feature_columns(lag_mode)
        self.params: dict[str, Any] = {
            "depth": depth,
            "learning_rate": learning_rate,
            "iterations": iterations,
            "l2_leaf_reg": l2_leaf_reg,
            "loss_function": "RMSE",
            "random_seed": SEED,
            "thread_count": -1,
            "verbose": 0,
            "allow_writing_files": False,
        }
        self.model: Any = None

    def fit(self, train_df: pd.DataFrame) -> None:
        df = train_df[train_df["is_observed"]].copy()
        if self.history_days is not None and not df.empty:
            cutoff = df.index.max() - pd.Timedelta(days=self.history_days)
            df = df[df.index >= cutoff]

        X = df[self.feature_cols]
        y = df["cnt"].to_numpy(dtype=float)
        self.model = CatBoostRegressor(**self.params)
        self.model.fit(X, y)

    def predict_day(self, day_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("CatBoost model must be fitted before predict_day.")
        raw = np.asarray(self.model.predict(day_df[self.feature_cols]), dtype=float)
        return raw, np.maximum(0.0, raw)

    def explain_rows(self, rows_df: pd.DataFrame) -> tuple[np.ndarray, float]:
        if self.model is None:
            raise RuntimeError("CatBoost model must be fitted before explaining.")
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
    def load(cls, path: Path) -> CatBoostForecaster:
        payload = joblib.load(path)
        obj = cls(
            lag_mode=payload["lag_mode"],
            history_days=payload["history_days"],
        )
        obj.feature_cols = payload["feature_cols"]
        obj.params = payload["params"]
        obj.model = payload["model"]
        return obj


class XGBoostForecaster(BaseForecaster):
    """Depth-wise histogram gradient boosted trees for comparison alongside LightGBM."""

    name = "XGBoost (Histogram GBDT)"

    def __init__(
        self,
        lag_mode: str = "extended",
        history_days: int | None = None,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        n_estimators: int = 350,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 2.0,
    ) -> None:
        self.lag_mode = lag_mode
        self.history_days = history_days
        self.feature_cols = get_feature_columns(lag_mode)
        self.params: dict[str, Any] = {
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_lambda": reg_lambda,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": SEED,
            "n_jobs": -1,
        }
        self.model: xgb.XGBRegressor | None = None

    def fit(self, train_df: pd.DataFrame) -> None:
        df = train_df[train_df["is_observed"]].copy()
        if self.history_days is not None and not df.empty:
            cutoff = df.index.max() - pd.Timedelta(days=self.history_days)
            df = df[df.index >= cutoff]

        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(df[self.feature_cols], df["cnt"].to_numpy(dtype=float))

    def predict_day(self, day_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("XGBoost model must be fitted before predict_day.")
        raw = np.asarray(self.model.predict(day_df[self.feature_cols]), dtype=float)
        return raw, np.maximum(0.0, raw)
