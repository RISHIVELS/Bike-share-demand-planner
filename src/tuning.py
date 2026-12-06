"""Pre-test chronological hyperparameter tuning and 3-regime weather ablation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import VAL_END, VAL_START
from src.evaluation import run_rolling_backtest
from src.features import build_features
from src.models.lgbm_model import LightGBMForecaster


def run_pretest_tuning(grid_df: pd.DataFrame) -> dict[str, Any]:
    """Tune 4 LightGBM settings strictly on the 28-day pre-test validation window."""
    feat_by_regime = {
        "forecast": build_features(grid_df, weather_regime="forecast"),
    }

    best_cfg: dict[str, Any] = {
        "history_days": None,
        "lag_mode": "extended",
        "max_depth": 6,
        "num_leaves": 31,
        "min_child_samples": 20,
        "learning_rate": 0.05,
        "n_estimators": 350,
        "objective": "regression",
    }

    experiments: list[dict[str, Any]] = []

    def _eval_candidate(setting_name: str, label: str, cfg: dict[str, Any]) -> dict[str, Any]:
        df_feat = feat_by_regime["forecast"]
        # Weekly expanding refits during pre-test sweep keep hyperparameter selection
        # fast while preserving strict chronological cutoff and daily feature rolling.
        _, metrics, elapsed = run_rolling_backtest(
            df_feat,
            lambda c=cfg: LightGBMForecaster(**c),
            VAL_START,
            VAL_END,
            refit_every_n_days=7,
        )
        row = {
            "setting": setting_name,
            "candidate": label,
            "val_mae": round(metrics["mae"], 3),
            "val_rmse": round(metrics["rmse"], 3),
            "runtime_sec": round(elapsed, 2),
            "config": dict(cfg),
        }
        experiments.append(row)
        return row

    # Setting 1: Training history window (keep other defaults fixed).
    hist_runs = []
    for label, hist_days in [
        ("90 days", 90),
        ("180 days", 180),
        ("365 days", 365),
        ("Full expanding history", None),
    ]:
        cand = {**best_cfg, "history_days": hist_days}
        hist_runs.append(_eval_candidate("1. History Window", label, cand))
    best_hist = min(hist_runs, key=lambda r: r["val_mae"])
    best_cfg = dict(best_hist["config"])

    # Setting 2: Lag and rolling feature design.
    lag_runs = []
    for label, lag_mode in [
        ("No Lags (Calendar + Weather)", "none"),
        ("Basic Lags (24h, 168h)", "basic"),
        ("Extended Lags + Rolling", "extended"),
    ]:
        cand = {**best_cfg, "lag_mode": lag_mode}
        lag_runs.append(_eval_candidate("2. Lag & Rolling Features", label, cand))
    best_lag = min(lag_runs, key=lambda r: r["val_mae"])
    best_cfg = dict(best_lag["config"])

    # Setting 3: Tree complexity (depth / leaves / regularization).
    depth_runs = []
    for label, depth, leaves, min_child in [
        ("Shallow (depth=4, leaves=15)", 4, 15, 40),
        ("Medium (depth=6, leaves=31)", 6, 31, 20),
        ("Deep (depth=8, leaves=63)", 8, 63, 10),
    ]:
        cand = {
            **best_cfg,
            "max_depth": depth,
            "num_leaves": leaves,
            "min_child_samples": min_child,
        }
        depth_runs.append(_eval_candidate("3. Tree Complexity", label, cand))
    best_depth = min(depth_runs, key=lambda r: r["val_mae"])
    best_cfg = dict(best_depth["config"])

    # Setting 4: Learning rate, tree count, and loss function.
    lr_runs = []
    for label, lr, n_est, obj in [
        ("lr=0.03, trees=500 (L2)", 0.03, 500, "regression"),
        ("lr=0.05, trees=350 (L2)", 0.05, 350, "regression"),
        ("lr=0.05, trees=350 (Huber)", 0.05, 350, "huber"),
        ("lr=0.10, trees=200 (L2)", 0.10, 200, "regression"),
    ]:
        cand = {
            **best_cfg,
            "learning_rate": lr,
            "n_estimators": n_est,
            "objective": obj,
        }
        lr_runs.append(_eval_candidate("4. Learning Rate & Objective", label, cand))
    best_lr = min(lr_runs, key=lambda r: r["val_mae"])
    best_cfg = dict(best_lr["config"])

    return {
        "val_window": f"{VAL_START} to {VAL_END}",
        "best_config": best_cfg,
        "best_val_mae": best_lr["val_mae"],
        "best_val_rmse": best_lr["val_rmse"],
        "experiments": experiments,
    }


def run_weather_ablation(
    grid_df: pd.DataFrame,
    best_cfg: dict[str, Any],
    start_date: str,
    end_date: str,
    forecast_override: tuple[dict[str, float], float] | None = None,
) -> list[dict[str, Any]]:
    """Benchmark persistence weather vs. noisy 24h forecast vs. oracle observed weather."""
    regimes = [
        ("Regime A: Persistence (Yesterday's Weather Only)", "persistence", "Zero future info lower bound"),
        ("Regime B: Realistic 24h Forecast (Operational Default)", "forecast", "NOAA-calibrated forecast error"),
        ("Regime C: Oracle Observed Weather (Reference Only)", "oracle", "Non-operational upper bound"),
    ]
    rows: list[dict[str, Any]] = []
    for label, regime_key, note in regimes:
        if regime_key == "forecast" and forecast_override is not None:
            metrics, elapsed = forecast_override
        else:
            df_feat = build_features(grid_df, weather_regime=regime_key)
            _, metrics, elapsed = run_rolling_backtest(
                df_feat,
                lambda c=best_cfg: LightGBMForecaster(**c),
                start_date,
                end_date,
                refit_every_n_days=1,
            )
        rows.append(
            {
                "regime": label,
                "regime_key": regime_key,
                "mae": round(metrics["mae"], 3),
                "rmse": round(metrics["rmse"], 3),
                "runtime_sec": round(elapsed, 2),
                "note": note,
            }
        )
    return rows
