"""Shared configuration, chronological splits, and plain-English concept mappings."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DAILY_MODELS_DIR = ARTIFACTS_DIR / "daily_models"

RAW_HOUR_CSV = DATA_RAW_DIR / "hour.csv"
PROCESSED_GRID_PATH = DATA_PROCESSED_DIR / "hourly_grid.parquet"

UCI_DATASET_URLS = (
    "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip",
)

SEED = 42
FORECAST_CUTOFF_HOUR = 23

# Exact chronological boundaries: 28-day pre-test validation + 28-day held-out test.
GRID_START = "2011-01-01 00:00:00"
GRID_END = "2012-12-31 23:00:00"
VAL_START = "2012-11-06"
VAL_END = "2012-12-03"
TEST_START = "2012-12-04"
TEST_END = "2012-12-31"

# Columns dropped immediately at ingestion to prevent target or collinearity leakage.
FORBIDDEN_COLUMNS = ("casual", "registered", "instant", "atemp")

# UCI normalized scales back to physical units for human-readable operator text.
TEMP_SCALE_C = 41.0
HUM_SCALE_PCT = 100.0
WIND_SCALE_KMH = 67.0

WEATHER_LABELS = {
    1: "Clear",
    2: "Cloudy / Misty",
    3: "Light Rain / Snow",
    4: "Heavy Storm",
}

WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)

# Every model feature maps to exactly one operator-facing concept so TreeSHAP
# attributions aggregate cleanly without exposing raw column names.
CONCEPT_WEATHER = "Weather Forecast"
CONCEPT_CALENDAR = "Schedule & Calendar"
CONCEPT_RECENT = "Recent Ridership Trend"
CONCEPT_SEASON = "Time of Year"
CONCEPT_TREND = "Overall Ridership Level"

CONCEPT_ORDER = (
    CONCEPT_WEATHER,
    CONCEPT_CALENDAR,
    CONCEPT_RECENT,
    CONCEPT_SEASON,
    CONCEPT_TREND,
)

FEATURE_TO_CONCEPT = {
    "forecast_temp": CONCEPT_WEATHER,
    "forecast_hum": CONCEPT_WEATHER,
    "forecast_windspeed": CONCEPT_WEATHER,
    "forecast_weathersit": CONCEPT_WEATHER,
    "temp_vs_7d_mean": CONCEPT_WEATHER,
    "forecast_day_mean_temp": CONCEPT_WEATHER,
    "forecast_day_rain_hours": CONCEPT_WEATHER,
    "hour": CONCEPT_CALENDAR,
    "sin_hour": CONCEPT_CALENDAR,
    "cos_hour": CONCEPT_CALENDAR,
    "dayofweek": CONCEPT_CALENDAR,
    "is_workingday": CONCEPT_CALENDAR,
    "is_holiday": CONCEPT_CALENDAR,
    "is_holiday_eve": CONCEPT_CALENDAR,
    "cnt_lag_24": CONCEPT_RECENT,
    "cnt_lag_48": CONCEPT_RECENT,
    "cnt_lag_168": CONCEPT_RECENT,
    "cnt_lag_336": CONCEPT_RECENT,
    "rolling_7d_same_hour_mean": CONCEPT_RECENT,
    "rolling_28d_same_hour_mean": CONCEPT_RECENT,
    "rolling_4w_same_dow_hour_mean": CONCEPT_RECENT,
    "prev_day_total_cnt": CONCEPT_RECENT,
    "prev_7d_daily_mean_cnt": CONCEPT_RECENT,
    "was_yesterday_holiday": CONCEPT_RECENT,
    "month": CONCEPT_SEASON,
    "sin_doy": CONCEPT_SEASON,
    "cos_doy": CONCEPT_SEASON,
    "days_since_start": CONCEPT_TREND,
}


def temp_to_celsius(norm_temp: float) -> float:
    return float(norm_temp) * TEMP_SCALE_C


def hum_to_pct(norm_hum: float) -> float:
    return float(norm_hum) * HUM_SCALE_PCT


def wind_to_kmh(norm_wind: float) -> float:
    return float(norm_wind) * WIND_SCALE_KMH


def weather_label(code: float | int) -> str:
    return WEATHER_LABELS.get(int(round(code)), "Mixed Conditions")


def format_hour_12h(hour: int) -> str:
    hour = int(hour) % 24
    if hour == 0:
        return "12:00 AM"
    if hour < 12:
        return f"{hour}:00 AM"
    if hour == 12:
        return "12:00 PM"
    return f"{hour - 12}:00 PM"
