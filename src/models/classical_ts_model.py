"""Classical time-series forecasters: Prophet (with weather regressors) and Harmonic-ARX."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.models.base import BaseForecaster

try:
    from prophet import Prophet

    HAS_PROPHET = True
except ImportError:  # pragma: no cover - optional dependency
    Prophet = None
    HAS_PROPHET = False


class ProphetForecaster(BaseForecaster):
    """Meta Prophet with daily/weekly/yearly Fourier seasonality, US holidays, and weather."""

    name = "Prophet (Additive TS)"

    def __init__(self, history_days: int = 365) -> None:
        if not HAS_PROPHET:
            raise ImportError("prophet is not installed.")
        self.history_days = history_days
        self.model: Prophet | None = None
        # Silence cmdstanpy/prophet chatter during 28 daily rolling refits.
        logging.getLogger("prophet").setLevel(logging.ERROR)
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

    def _prepare_frame(self, df: pd.DataFrame, include_y: bool) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "ds": df.index,
                "forecast_temp": df["forecast_temp"].astype(float).to_numpy(),
                "forecast_hum": df["forecast_hum"].astype(float).to_numpy(),
                "forecast_windspeed": df["forecast_windspeed"].astype(float).to_numpy(),
                "is_rain": (df["forecast_weathersit"] >= 3).astype(float).to_numpy(),
            }
        )
        if include_y:
            out["y"] = df["cnt"].astype(float).to_numpy()
        return out

    def fit(self, train_df: pd.DataFrame) -> None:
        df = train_df[train_df["is_observed"]].copy()
        if self.history_days is not None and not df.empty:
            cutoff = df.index.max() - pd.Timedelta(days=self.history_days)
            df = df[df.index >= cutoff]

        p_df = self._prepare_frame(df, include_y=True)
        model = Prophet(
            daily_seasonality=8,
            weekly_seasonality=4,
            yearly_seasonality=4,
            changepoint_prior_scale=0.05,
            seasonality_mode="additive",
            mcmc_samples=0,
            uncertainty_samples=0,
        )
        model.add_country_holidays(country_name="US")
        for col in ("forecast_temp", "forecast_hum", "forecast_windspeed", "is_rain"):
            model.add_regressor(col)
        model.fit(p_df)
        self.model = model

    def predict_day(self, day_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Prophet model must be fitted before predict_day.")
        future = self._prepare_frame(day_df, include_y=False)
        fc = self.model.predict(future)
        raw = fc["yhat"].to_numpy(dtype=float)
        return raw, np.maximum(0.0, raw)


class HarmonicARXForecaster(BaseForecaster):
    """Classical statsmodels harmonic regression with exogenous weather and >=24h AR terms."""

    name = "Harmonic ARX (Statsmodels)"

    def __init__(self, history_days: int = 365) -> None:
        self.history_days = history_days
        self.result = None
        self.train_medians: pd.Series | None = None
        self.feature_cols: list[str] = []

    def _design_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        # Hour-of-day x workingday dummies capture commuter vs weekend diurnal shape linearly.
        for h in range(24):
            is_h = (df["hour"] == h).astype(float)
            X[f"work_h{h}"] = is_h * df["is_workingday"].astype(float)
            X[f"off_h{h}"] = is_h * (1.0 - df["is_workingday"].astype(float))

        X["is_holiday"] = df["is_holiday"].astype(float)
        X["is_holiday_eve"] = df["is_holiday_eve"].astype(float)
        X["forecast_temp"] = df["forecast_temp"].astype(float)
        X["forecast_temp_sq"] = X["forecast_temp"] ** 2
        X["forecast_hum"] = df["forecast_hum"].astype(float)
        X["forecast_windspeed"] = df["forecast_windspeed"].astype(float)
        X["is_rain"] = (df["forecast_weathersit"] >= 3).astype(float)
        X["sin_doy"] = df["sin_doy"].astype(float)
        X["cos_doy"] = df["cos_doy"].astype(float)
        X["days_since_start"] = df["days_since_start"].astype(float) / 365.0
        X["cnt_lag_24"] = df["cnt_lag_24"].astype(float)
        X["cnt_lag_168"] = df["cnt_lag_168"].astype(float)
        return X

    def fit(self, train_df: pd.DataFrame) -> None:
        df = train_df[train_df["is_observed"]].copy()
        if self.history_days is not None and not df.empty:
            cutoff = df.index.max() - pd.Timedelta(days=self.history_days)
            df = df[df.index >= cutoff]

        X = self._design_matrix(df)
        self.train_medians = X.median()
        X = X.fillna(self.train_medians)
        self.feature_cols = list(X.columns)

        y = df["cnt"].to_numpy(dtype=float)
        # Small L2 penalty stabilizes collinear hour/lag terms during daily refits.
        model = sm.OLS(y, sm.add_constant(X, has_constant="add"))
        self.result = model.fit_regularized(alpha=0.05, L1_wt=0.0)

    def predict_day(self, day_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.result is None or self.train_medians is None:
            raise RuntimeError("HarmonicARX model must be fitted before predict_day.")
        X = self._design_matrix(day_df).fillna(self.train_medians)[self.feature_cols]
        X_const = sm.add_constant(X, has_constant="add")
        raw = np.asarray(self.result.predict(X_const), dtype=float)
        return raw, np.maximum(0.0, raw)
