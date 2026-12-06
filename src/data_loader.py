"""Dataset ingestion, complete 17,544-hour grid alignment, and causal weather proxy."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import requests

from src.config import (
    FORBIDDEN_COLUMNS,
    GRID_END,
    GRID_START,
    PROCESSED_GRID_PATH,
    RAW_HOUR_CSV,
    SEED,
    TEMP_SCALE_C,
    UCI_DATASET_URLS,
)


def download_uci_hour_csv(dest_path: Path = RAW_HOUR_CSV) -> Path:
    """Fetch the official UCI Bike Sharing hourly dataset if not cached locally."""
    if dest_path.exists():
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None

    for url in UCI_DATASET_URLS:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                member = next(
                    (name for name in zf.namelist() if name.endswith("hour.csv")),
                    None,
                )
                if member is None:
                    raise FileNotFoundError("hour.csv not found inside UCI zip archive")
                dest_path.write_bytes(zf.read(member))
            return dest_path
        except Exception as exc:  # noqa: BLE001 - try fallback mirror before failing
            last_err = exc

    raise RuntimeError(f"Could not download UCI Bike Sharing dataset: {last_err}")


def _simulate_weather_forecast(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Create a seeded NOAA-calibrated 24h weather forecast proxy from observed weather.

    UCI logs only actual observed weather. Training and testing against a calibrated
    noisy forecast avoids silent oracle leakage while letting us ablate against both
    strict D-1 persistence and oracle weather.
    """
    rng = np.random.default_rng(seed)
    n_rows = len(df)
    dates = df.index.normalize()
    unique_days = dates.unique()
    day_index = pd.Series(np.arange(len(unique_days)), index=unique_days)
    day_ids = dates.map(day_index).to_numpy()

    # Day-level bias + hourly jitter (~1.5 C total RMSE on normalized 41 C scale).
    day_temp_err = rng.normal(0.0, 1.2 / TEMP_SCALE_C, size=len(unique_days))[day_ids]
    hr_temp_err = rng.normal(0.0, 0.8 / TEMP_SCALE_C, size=n_rows)
    df["forecast_temp"] = np.clip(df["actual_temp"] + day_temp_err + hr_temp_err, 0.0, 1.0)

    day_hum_err = rng.normal(0.0, 0.05, size=len(unique_days))[day_ids]
    hr_hum_err = rng.normal(0.0, 0.05, size=n_rows)
    df["forecast_hum"] = np.clip(df["actual_hum"] + day_hum_err + hr_hum_err, 0.0, 1.0)

    hr_wind_err = rng.normal(0.0, 0.075, size=n_rows)
    df["forecast_windspeed"] = np.clip(df["actual_windspeed"] + hr_wind_err, 0.0, 1.0)

    # Restrict category errors to adjacent weather states so clear skies never flip to storm.
    transitions = {
        1: ([1, 2], [0.88, 0.12]),
        2: ([1, 2, 3], [0.10, 0.80, 0.10]),
        3: ([2, 3], [0.15, 0.85]),
        4: ([3, 4], [0.20, 0.80]),
    }
    obs_ws = df["actual_weathersit"].astype(int).to_numpy()
    u = rng.random(size=n_rows)
    fc_ws = np.empty(n_rows, dtype=int)
    for idx, state in enumerate(obs_ws):
        choices, probs = transitions.get(int(state), ([2, 3], [0.15, 0.85]))
        cum = 0.0
        picked = choices[-1]
        for c, p in zip(choices, probs):
            cum += p
            if u[idx] <= cum:
                picked = c
                break
        fc_ws[idx] = picked
    df["forecast_weathersit"] = fc_ws
    return df


def build_hourly_grid(
    raw_csv: Path = RAW_HOUR_CSV,
    output_path: Path = PROCESSED_GRID_PATH,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Load hour.csv, drop leaky columns, and align onto a causal 17,544-hour grid."""
    if output_path.exists() and not force_rebuild:
        return pd.read_parquet(output_path)

    download_uci_hour_csv(raw_csv)
    raw = pd.read_csv(raw_csv)

    # Drop target components and collinear/index fields immediately upon load.
    to_drop = [col for col in FORBIDDEN_COLUMNS if col in raw.columns]
    raw = raw.drop(columns=to_drop)

    raw["timestamp"] = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    raw = raw.sort_values("timestamp").set_index("timestamp")

    # Reindexing onto a complete hourly grid prevents shift(24)/shift(168) from
    # jumping across the 165 missing hours (such as Hurricane Sandy in Oct 2012).
    full_index = pd.date_range(GRID_START, GRID_END, freq="h", name="timestamp")
    df = raw.reindex(full_index)
    df["is_observed"] = df["cnt"].notna()

    # Keep missing cnt as NaN; forward-fill weather strictly causally (never bfill).
    weather_cols = ["temp", "hum", "windspeed", "weathersit"]
    df[weather_cols] = df[weather_cols].ffill()
    if df[weather_cols].isna().any().any():
        raise ValueError("Causal weather forward-fill left missing values on the hourly grid.")

    df = df.rename(
        columns={
            "temp": "actual_temp",
            "hum": "actual_hum",
            "windspeed": "actual_windspeed",
            "weathersit": "actual_weathersit",
        }
    )
    df["actual_weathersit"] = df["actual_weathersit"].astype(int)

    # Reconstruct calendar attributes deterministically from timestamps + DC public holidays
    # rather than shifting target-period columns backward.
    dc_holidays = holidays.US(subdiv="DC", years=[2011, 2012, 2013])
    dates_py = pd.Series(df.index.date, index=df.index)

    df["hour"] = df.index.hour.astype(int)
    df["dayofweek"] = df.index.dayofweek.astype(int)
    df["month"] = df.index.month.astype(int)
    df["year"] = df.index.year.astype(int)

    cal_holiday = dates_py.map(lambda d: 1 if d in dc_holidays else 0)
    if "holiday" in df.columns:
        df["is_holiday"] = df["holiday"].fillna(cal_holiday).astype(int)
    else:
        df["is_holiday"] = cal_holiday.astype(int)

    df["is_workingday"] = ((df["dayofweek"] < 5) & (df["is_holiday"] == 0)).astype(int)
    df["is_holiday_eve"] = dates_py.map(
        lambda d: 1 if (d + pd.Timedelta(days=1)) in dc_holidays else 0
    ).astype(int)
    df["was_yesterday_holiday"] = dates_py.map(
        lambda d: 1 if (d - pd.Timedelta(days=1)) in dc_holidays else 0
    ).astype(int)

    # Persist D-1 same-hour weather for the zero-future-weather ablation baseline.
    for col in ("temp", "hum", "windspeed", "weathersit"):
        shifted = df[f"actual_{col}"].shift(24)
        # Only the first 24 hours of 2011-01-01 lack a prior day; fill from hour 0..23
        # of 2011-01-01 (22 months before Val/Test) so no NaNs remain.
        df[f"persist_{col}"] = shifted.fillna(df[f"actual_{col}"])
    df["persist_weathersit"] = df["persist_weathersit"].astype(int)

    df = _simulate_weather_forecast(df, seed=SEED)

    keep_cols = [
        "cnt",
        "is_observed",
        "hour",
        "dayofweek",
        "month",
        "year",
        "is_holiday",
        "is_workingday",
        "is_holiday_eve",
        "was_yesterday_holiday",
        "actual_temp",
        "actual_hum",
        "actual_windspeed",
        "actual_weathersit",
        "persist_temp",
        "persist_hum",
        "persist_windspeed",
        "persist_weathersit",
        "forecast_temp",
        "forecast_hum",
        "forecast_windspeed",
        "forecast_weathersit",
    ]
    df = df[keep_cols]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path)
    return df
