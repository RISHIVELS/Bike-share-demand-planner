"""Leakage-proof feature engineering strictly respecting the D-1 23:00 cutoff."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_TO_CONCEPT

LAG_FEATURE_SETS = {
    "none": [],
    "basic": ["cnt_lag_24", "cnt_lag_168"],
    "extended": [
        "cnt_lag_24",
        "cnt_lag_48",
        "cnt_lag_168",
        "cnt_lag_336",
        "rolling_7d_same_hour_mean",
        "rolling_28d_same_hour_mean",
        "rolling_4w_same_dow_hour_mean",
        "prev_day_total_cnt",
        "prev_7d_daily_mean_cnt",
        "was_yesterday_holiday",
    ],
}

WEATHER_PREFIX_BY_REGIME = {
    "persistence": "persist",
    "forecast": "forecast",
    "oracle": "actual",
}


def get_feature_columns(lag_mode: str = "extended") -> list[str]:
    """Return ordered model input columns for a given lag configuration."""
    if lag_mode not in LAG_FEATURE_SETS:
        raise ValueError(f"Unknown lag_mode: {lag_mode}")

    calendar_weather_cols = [
        "hour",
        "sin_hour",
        "cos_hour",
        "dayofweek",
        "is_workingday",
        "is_holiday",
        "is_holiday_eve",
        "month",
        "sin_doy",
        "cos_doy",
        "days_since_start",
        "forecast_temp",
        "forecast_hum",
        "forecast_windspeed",
        "forecast_weathersit",
        "temp_vs_7d_mean",
        "forecast_day_mean_temp",
        "forecast_day_rain_hours",
    ]
    cols = calendar_weather_cols + LAG_FEATURE_SETS[lag_mode]
    # Keep feature-to-concept coverage verified whenever feature lists change.
    missing_map = [c for c in cols if c not in FEATURE_TO_CONCEPT]
    if missing_map:
        raise KeyError(f"Features missing from FEATURE_TO_CONCEPT: {missing_map}")
    return cols


def build_features(
    grid_df: pd.DataFrame,
    weather_regime: str = "forecast",
) -> pd.DataFrame:
    """Construct forecast-time features from the complete hourly grid.

    Every demand lag uses >= 24 hours of shift so that predicting all 24 hours of
    day D relies exclusively on counts observed at or before D-1 23:00.
    """
    if weather_regime not in WEATHER_PREFIX_BY_REGIME:
        raise ValueError(f"Unknown weather_regime: {weather_regime}")

    df = grid_df.copy()
    prefix = WEATHER_PREFIX_BY_REGIME[weather_regime]

    # Map the selected weather regime onto canonical model input column names.
    df["forecast_temp"] = df[f"{prefix}_temp"].astype(float)
    df["forecast_hum"] = df[f"{prefix}_hum"].astype(float)
    df["forecast_windspeed"] = df[f"{prefix}_windspeed"].astype(float)
    df["forecast_weathersit"] = df[f"{prefix}_weathersit"].astype(int)

    # Cyclical encodings preserve midnight wrap-around and annual seasonal continuity.
    df["sin_hour"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    doy = df.index.dayofyear.astype(float)
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 366.0)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 366.0)
    df["days_since_start"] = (df.index - df.index[0]).total_seconds() / 86400.0

    # Strict >= 24h demand lags.
    cnt = df["cnt"]
    df["cnt_lag_24"] = cnt.shift(24)
    df["cnt_lag_48"] = cnt.shift(48)
    df["cnt_lag_168"] = cnt.shift(168)
    df["cnt_lag_336"] = cnt.shift(336)

    # Same-hour rolling averages computed strictly across prior days (k >= 1).
    df["rolling_7d_same_hour_mean"] = pd.concat(
        [cnt.shift(24 * k) for k in range(1, 8)], axis=1
    ).mean(axis=1)
    df["rolling_28d_same_hour_mean"] = pd.concat(
        [cnt.shift(24 * k) for k in range(1, 29)], axis=1
    ).mean(axis=1)
    df["rolling_4w_same_dow_hour_mean"] = pd.concat(
        [cnt.shift(168 * k) for k in range(1, 5)], axis=1
    ).mean(axis=1)

    # Scale observed hours on D-1 to a 24h equivalent so partial-outage days don't
    # masquerade as low-demand days; drop to NaN if fewer than 12 hours were logged.
    dates = df.index.normalize()
    daily_stats = df.groupby(dates)["cnt"].agg(["count", "mean"])
    daily_total = np.where(daily_stats["count"] >= 12, daily_stats["mean"] * 24.0, np.nan)
    daily_series = pd.Series(daily_total, index=daily_stats.index)
    prev_day_series = daily_series.shift(1)
    prev_7d_series = daily_series.shift(1).rolling(7, min_periods=1).mean()

    df["prev_day_total_cnt"] = dates.map(prev_day_series)
    df["prev_7d_daily_mean_cnt"] = dates.map(prev_7d_series)

    # Compare tomorrow's weather forecast strictly against the past 7 days of observed temp.
    past_7d_temp = (
        df["actual_temp"]
        .resample("D")
        .mean()
        .shift(1)
        .rolling(7, min_periods=1)
        .mean()
    )
    df["temp_vs_7d_mean"] = df["forecast_temp"] - dates.map(past_7d_temp)

    # Day-level weather summaries reflect the 24h weather forecast issued for day D.
    day_mean_temp = df.groupby(dates)["forecast_temp"].transform("mean")
    day_rain_hrs = (df["forecast_weathersit"] >= 3).groupby(dates).transform("sum")
    df["forecast_day_mean_temp"] = day_mean_temp.astype(float)
    df["forecast_day_rain_hours"] = day_rain_hrs.astype(float)

    return df
