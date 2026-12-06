"""True daily rolling 24h-ahead evaluation engine and causal residual intervals."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute MAE and RMSE strictly on observed target hours."""
    yt = np.asarray(y_true, dtype=float)[mask]
    yp = np.asarray(y_pred, dtype=float)[mask]
    err = yt - yp
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "n_obs": int(mask.sum()),
    }


def run_rolling_backtest(
    df: pd.DataFrame,
    model_factory: Callable[[], BaseForecaster],
    start_date: str,
    end_date: str,
    save_models_dir: Path | None = None,
    refit_every_n_days: int = 1,
) -> tuple[pd.DataFrame, dict[str, float], float]:
    """Execute rolling 24-hour-ahead forecasts across [start_date, end_date]."""
    t0 = time.perf_counter()
    model = model_factory()
    days = pd.date_range(start_date, end_date, freq="D")

    records: list[pd.DataFrame] = []
    for day_idx, day in enumerate(days):
        day_start = day.normalize()
        day_end = day_start + pd.Timedelta(hours=23)

        train_df = df.loc[df.index < day_start]
        day_df = df.loc[(df.index >= day_start) & (df.index <= day_end)]

        if len(day_df) != 24:
            raise ValueError(f"Expected 24 hourly rows for {day.date()}, found {len(day_df)}")
        if not train_df.empty and train_df.index.max() >= day_start:
            raise AssertionError("Causality violation: training slice includes target day.")

        if day_idx % max(1, refit_every_n_days) == 0:
            model.fit(train_df)
        raw, clipped = model.predict_day(day_df)

        if save_models_dir is not None and hasattr(model, "save"):
            model.save(save_models_dir / f"{day.strftime('%Y-%m-%d')}.joblib")

        day_out = pd.DataFrame(
            {
                "timestamp": day_df.index,
                "date": day.strftime("%Y-%m-%d"),
                "hour": day_df["hour"].to_numpy(dtype=int),
                "is_observed": day_df["is_observed"].to_numpy(dtype=bool),
                "actual": day_df["cnt"].to_numpy(dtype=float),
                "pred_raw": raw,
                "pred_clip": clipped,
            }
        )
        records.append(day_out)

    elapsed = time.perf_counter() - t0
    pred_df = pd.concat(records, ignore_index=True)
    metrics = compute_metrics(
        pred_df["actual"].to_numpy(),
        pred_df["pred_clip"].to_numpy(),
        pred_df["is_observed"].to_numpy(dtype=bool),
    )
    return pred_df, metrics, float(elapsed)


def attach_causal_prediction_intervals(
    test_pred_df: pd.DataFrame,
    prior_pred_df: pd.DataFrame,
    window_days: int = 60,
    min_hour_samples: int = 12,
) -> pd.DataFrame:
    """Add leakage-free 80% empirical prediction intervals from strictly past residuals."""
    combined = pd.concat([prior_pred_df, test_pred_df], ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"])
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    combined["residual"] = combined["actual"] - combined["pred_clip"]

    out = test_pred_df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    p10_vals = np.empty(len(out), dtype=float)
    p90_vals = np.empty(len(out), dtype=float)

    for idx, row in out.iterrows():
        day_start = pd.Timestamp(row["date"])
        lookback_start = day_start - pd.Timedelta(days=window_days)

        hist = combined[
            (combined["timestamp"] >= lookback_start)
            & (combined["timestamp"] < day_start)
            & (combined["is_observed"])
        ]
        hr_hist = hist[hist["hour"] == int(row["hour"])]
        if len(hr_hist) >= min_hour_samples:
            errs = hr_hist["residual"].to_numpy(dtype=float)
        elif len(hist) > 0:
            errs = hist["residual"].to_numpy(dtype=float)
        else:
            errs = np.array([-30.0, 30.0])

        q10, q90 = np.quantile(errs, [0.10, 0.90])
        p10_vals[idx] = max(0.0, float(row["pred_clip"]) + float(q10))
        p90_vals[idx] = max(p10_vals[idx], float(row["pred_clip"]) + float(q90))

    out["pred_p10"] = p10_vals
    out["pred_p90"] = p90_vals
    return out
