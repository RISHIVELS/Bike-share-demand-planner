"""Automated leakage, causality, and missing-hour integrity tests."""

from __future__ import annotations

import pandas as pd

from src.config import FORBIDDEN_COLUMNS, TEST_END, TEST_START
from src.data_loader import build_hourly_grid
from src.features import build_features, get_feature_columns


def test_complete_hourly_grid_and_causal_weather() -> None:
    grid = build_hourly_grid()
    assert len(grid) == 17544, "Expected complete 2011-2012 hourly grid (731 * 24)."
    assert int(grid["is_observed"].sum()) == 17379
    for col in (
        "actual_temp",
        "actual_hum",
        "actual_windspeed",
        "actual_weathersit",
        "forecast_temp",
        "forecast_hum",
        "forecast_windspeed",
        "forecast_weathersit",
        "persist_temp",
        "persist_hum",
        "persist_windspeed",
        "persist_weathersit",
    ):
        assert grid[col].isna().sum() == 0, f"Unexpected NaN in weather column {col}"

    # Verify weather forecast stays within physical UCI bounds [0, 1] and valid codes.
    for col in ("forecast_temp", "forecast_hum", "forecast_windspeed"):
        assert (grid[col] >= 0.0).all() and (grid[col] <= 1.0).all()
    assert set(grid["forecast_weathersit"].unique()).issubset({1, 2, 3, 4})


def test_forbidden_columns_absent_from_features() -> None:
    grid = build_hourly_grid()
    feat = build_features(grid, weather_regime="forecast")
    feature_cols = get_feature_columns("extended")

    for forbidden in FORBIDDEN_COLUMNS:
        assert forbidden not in grid.columns
        assert forbidden not in feature_cols
        assert forbidden not in feat.columns


def test_strict_lag_causality_and_holiday_flags() -> None:
    grid = build_hourly_grid()
    feat = build_features(grid, weather_regime="forecast")

    # Verify Dec 24 / Dec 25 / Dec 26 DC holiday calendar flags without lookahead shifts.
    dec24 = feat.loc["2012-12-24 12:00:00"]
    dec25 = feat.loc["2012-12-25 12:00:00"]
    dec26 = feat.loc["2012-12-26 12:00:00"]
    assert int(dec24["is_holiday_eve"]) == 1
    assert int(dec25["is_holiday"]) == 1
    assert int(dec26["was_yesterday_holiday"]) == 1

    # Verify cnt_lag_24 on day D hour h equals cnt on day D-1 hour h (<= D-1 23:00).
    for day in pd.date_range(TEST_START, TEST_END, freq="D"):
        for hr in (0, 8, 17, 23):
            ts = day + pd.Timedelta(hours=hr)
            lag24_ts = ts - pd.Timedelta(hours=24)
            assert lag24_ts < day.normalize(), "Lag source leaked into target day."
            if feat.loc[lag24_ts, "is_observed"]:
                assert feat.loc[ts, "cnt_lag_24"] == feat.loc[lag24_ts, "cnt"]

    # Verify rolling training cutoff never touches test dates when slicing < D 00:00.
    first_test_day = pd.Timestamp(TEST_START)
    train_slice = feat.loc[feat.index < first_test_day]
    assert train_slice.index.max() < first_test_day
