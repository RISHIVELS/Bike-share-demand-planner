"""Master pipeline CLI: data -> tuning -> 6-model rolling test -> explainability -> audit."""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    DAILY_MODELS_DIR,
    TEST_END,
    TEST_START,
    VAL_END,
    VAL_START,
)
from src.data_loader import build_hourly_grid
from src.evaluation import attach_causal_prediction_intervals, run_rolling_backtest
from src.explainability import explain_tree_model_day
from src.faithfulness import run_faithfulness_audit
from src.features import build_features
from src.models.baseline import SeasonalNaiveForecaster
from src.models.chronos_model import HAS_CHRONOS, ChronosBoltForecaster
from src.models.classical_ts_model import HAS_PROPHET, HarmonicARXForecaster, ProphetForecaster
from src.models.dl_seq2seq_model import Seq2SeqGRUForecaster
from src.models.gbdt_alt_model import HAS_CATBOOST, CatBoostForecaster
from src.models.lgbm_model import LightGBMForecaster
from src.tuning import run_pretest_tuning, run_weather_ablation


def _daily_mae_series(pred_df: pd.DataFrame) -> pd.Series:
    obs = pred_df[pred_df["is_observed"]].copy()
    obs["abs_err"] = (obs["actual"] - obs["pred_clip"]).abs()
    return obs.groupby("date")["abs_err"].mean()


def run_all() -> None:
    t_pipeline_start = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DAILY_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Building causal 17,544-hour grid and NOAA-calibrated forecast proxy...", flush=True)
    grid_df = build_hourly_grid(force_rebuild=True)
    feat_df = build_features(grid_df, weather_regime="forecast")

    print("[2/6] Running pre-test chronological tuning (Nov 6 - Dec 3, 2012)...", flush=True)
    tuning_results = run_pretest_tuning(grid_df)
    best_lgb_cfg = tuning_results["best_config"]
    print(
        f"      Best LightGBM Val MAE={tuning_results['best_val_mae']:.2f}, "
        f"RMSE={tuning_results['best_val_rmse']:.2f}",
        flush=True,
    )

    # Compare tuned LightGBM vs. CatBoost strictly on Validation to pick the deployed GBDT
    # without peeking at the December test set.
    selected_family = "lgbm"
    val_gbdt_candidates: list[dict[str, Any]] = [
        {
            "family": "lgbm",
            "name": "Tuned LightGBM",
            "val_mae": tuning_results["best_val_mae"],
            "val_rmse": tuning_results["best_val_rmse"],
        }
    ]
    if HAS_CATBOOST:
        _, cb_val_metrics, cb_val_time = run_rolling_backtest(
            feat_df,
            lambda: CatBoostForecaster(lag_mode=best_lgb_cfg["lag_mode"]),
            VAL_START,
            VAL_END,
            refit_every_n_days=7,
        )
        val_gbdt_candidates.append(
            {
                "family": "catboost",
                "name": "CatBoost (Symmetric Trees)",
                "val_mae": round(cb_val_metrics["mae"], 3),
                "val_rmse": round(cb_val_metrics["rmse"], 3),
                "val_time": round(cb_val_time, 2),
            }
        )
        # Prefer CatBoost only if it beats LightGBM on Validation MAE AND runs comparably fast;
        # otherwise LightGBM remains default for its speed + leaf-wise accuracy.
        if cb_val_metrics["mae"] + 0.5 < tuning_results["best_val_mae"]:
            selected_family = "catboost"

    tuning_results["val_gbdt_comparison"] = val_gbdt_candidates
    tuning_results["selected_family"] = selected_family
    (ARTIFACTS_DIR / "tuning_results.json").write_text(json.dumps(tuning_results, indent=2))

    print("[3/6] Benchmarking all 6 models with true daily rolling 24h-ahead evaluation...", flush=True)
    model_specs: list[tuple[str, Any, bool]] = [
        ("baseline", lambda: SeasonalNaiveForecaster(), False),
        ("lgbm", lambda: LightGBMForecaster(**best_lgb_cfg), selected_family == "lgbm"),
    ]
    if HAS_CATBOOST:
        model_specs.append(
            (
                "catboost",
                lambda: CatBoostForecaster(lag_mode=best_lgb_cfg["lag_mode"]),
                selected_family == "catboost",
            )
        )
    if HAS_PROPHET:
        model_specs.append(("prophet", lambda: ProphetForecaster(history_days=365), False))
    else:
        model_specs.append(("harmonic_arx", lambda: HarmonicARXForecaster(history_days=365), False))

    model_specs.append(("seq2seq_gru", lambda: Seq2SeqGRUForecaster(), False))

    if HAS_CHRONOS:
        model_specs.append(("chronos_bolt", lambda: ChronosBoltForecaster(), False))

    comparison_rows: list[dict[str, Any]] = []
    merged_preds: pd.DataFrame | None = None
    lgbm_test_override: tuple[dict[str, float], float] | None = None

    for key, factory, save_daily in model_specs:
        save_dir = DAILY_MODELS_DIR if save_daily else None
        pred_df, metrics, elapsed = run_rolling_backtest(
            feat_df, factory, TEST_START, TEST_END, save_models_dir=save_dir, refit_every_n_days=1
        )
        if key == "lgbm":
            lgbm_test_override = (metrics, elapsed)
        inst = factory()
        row = {
            "model_key": key,
            "model_name": inst.name,
            "test_mae": round(metrics["mae"], 3),
            "test_rmse": round(metrics["rmse"], 3),
            "runtime_sec": round(elapsed, 2),
            "n_obs": metrics["n_obs"],
            "is_selected": save_daily,
        }
        comparison_rows.append(row)
        print(
            f"      {inst.name:34s} | MAE={metrics['mae']:6.2f} | "
            f"RMSE={metrics['rmse']:6.2f} | Time={elapsed:5.2f}s",
            flush=True,
        )

        if merged_preds is None:
            merged_preds = pred_df[["timestamp", "date", "hour", "is_observed", "actual"]].copy()
        merged_preds[f"pred_{key}"] = pred_df["pred_clip"].to_numpy()
        merged_preds[f"pred_raw_{key}"] = pred_df["pred_raw"].to_numpy()

    assert merged_preds is not None

    print("[4/6] Running 3-regime weather ablation on Test (Dec 4 - Dec 31, 2012)...", flush=True)
    weather_ablation = run_weather_ablation(
        grid_df,
        best_lgb_cfg,
        TEST_START,
        TEST_END,
        forecast_override=lgbm_test_override,
    )

    # Compute strictly past 60-day rolling residuals before Dec 4 for causal 80% intervals.
    best_factory = (
        (lambda: CatBoostForecaster(lag_mode=best_lgb_cfg["lag_mode"]))
        if selected_family == "catboost"
        else (lambda: LightGBMForecaster(**best_lgb_cfg))
    )
    prior_start = (pd.Timestamp(TEST_START) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    prior_end = (pd.Timestamp(TEST_START) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    prior_pred_df, _, _ = run_rolling_backtest(
        feat_df, best_factory, prior_start, prior_end, refit_every_n_days=7
    )

    best_test_df = merged_preds[
        ["timestamp", "date", "hour", "is_observed", "actual"]
    ].copy()
    best_test_df["pred_clip"] = merged_preds[f"pred_{selected_family}"]
    best_with_ci = attach_causal_prediction_intervals(best_test_df, prior_pred_df, window_days=60)
    merged_preds["pred_best"] = best_with_ci["pred_clip"].to_numpy()
    merged_preds["pred_p10"] = best_with_ci["pred_p10"].to_numpy()
    merged_preds["pred_p90"] = best_with_ci["pred_p90"].to_numpy()

    # Combine strictly past daily MAEs from prior 60 days + test days for causal confidence checks.
    past_daily_mae = pd.concat([_daily_mae_series(prior_pred_df), _daily_mae_series(best_test_df)])

    print("[5/6] Generating faithful explanations & running counterfactual validation audit...")
    loader_cls = CatBoostForecaster.load if selected_family == "catboost" else LightGBMForecaster.load
    faithfulness_report, best_expls, base_expls = run_faithfulness_audit(
        feat_df,
        DAILY_MODELS_DIR,
        model_loader=loader_cls,
        past_daily_mae=past_daily_mae,
    )

    # Store compact per-day explanations and concept attributions for the app.
    (ARTIFACTS_DIR / "explanations_best.json").write_text(json.dumps(best_expls, indent=2))
    (ARTIFACTS_DIR / "explanations_baseline.json").write_text(json.dumps(base_expls, indent=2))
    (ARTIFACTS_DIR / "faithfulness_report.json").write_text(
        json.dumps(faithfulness_report, indent=2)
    )

    # Save SHAP attribution table for quick inspection/export.
    shap_rows = []
    for expl in best_expls:
        row_s = {
            "date": expl["date"],
            "predicted_total": expl["predicted_total"],
            "typical_total": expl["typical_total"],
            "clipping_floor_adj_delta": expl["clipping_floor_adj_delta"],
            "max_additivity_error": expl["max_additivity_error"],
            "confidence": expl["confidence"]["level"],
        }
        row_s.update(expl["concept_deltas"])
        shap_rows.append(row_s)
    pd.DataFrame(shap_rows).to_parquet(ARTIFACTS_DIR / "shap_attributions.parquet", index=False)

    merged_preds.to_parquet(ARTIFACTS_DIR / "test_predictions.parquet", index=False)
    past_daily_mae.to_frame("daily_mae").to_parquet(ARTIFACTS_DIR / "past_daily_mae.parquet")

    total_elapsed = time.perf_counter() - t_pipeline_start
    comparison_payload = {
        "test_window": f"{TEST_START} to {TEST_END}",
        "selected_model_key": selected_family,
        "selected_model_name": next(r["model_name"] for r in comparison_rows if r["is_selected"]),
        "total_pipeline_runtime_sec": round(total_elapsed, 2),
        "models": sorted(comparison_rows, key=lambda r: r["test_mae"]),
        "weather_ablation": weather_ablation,
    }
    (ARTIFACTS_DIR / "model_comparison.json").write_text(json.dumps(comparison_payload, indent=2))

    print("[6/6] Pipeline complete.")
    print(
        f"      Total CPU runtime: {total_elapsed:.2f}s | "
        f"Faithfulness Sign Match: {faithfulness_report['overall_directional_consistency_pct']}% | "
        f"Pearson r: {faithfulness_report['overall_pearson_r']:.3f} | "
        f"Raw-name violations: {faithfulness_report['raw_feature_name_violations']}"
    )


if __name__ == "__main__":
    run_all()
