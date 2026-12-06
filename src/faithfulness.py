"""Automated faithfulness validation: additivity, perturbation checks, and plain-language audit."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import CONCEPT_RECENT, CONCEPT_WEATHER, TEST_END, TEST_START
from src.explainability import (
    explain_baseline_day,
    explain_tree_model_day,
    get_comparable_reference_days,
)
from src.models.baseline import SeasonalNaiveForecaster
from src.models.lgbm_model import LightGBMForecaster

# Reject any internal column name leaking into operator-facing prose.
RAW_FEATURE_PATTERN = re.compile(
    r"\b("
    r"hum|atemp|temp|weathersit|windspeed|workingday|dayofweek|dteday|cnt|"
    r"lag_\d+|cnt_lag_\d+|rolling_[a-z0-9_]+|sin_doy|cos_doy|sin_hour|cos_hour|"
    r"is_holiday|is_holiday_eve|was_yesterday_holiday|forecast_[a-z0-9_]+|"
    r"temp_vs_7d_mean|prev_day_total_cnt|prev_7d_daily_mean_cnt|days_since_start|"
    r"is_workingday|is_observed"
    r")\b"
)


def extract_all_operator_strings(expl: dict[str, Any]) -> list[str]:
    """Flatten every user-visible string from an explanation payload for text auditing."""
    texts = [
        expl["day_summary"],
        expl["rebalancing_advice"],
        expl["weather_brief"],
        *expl["driver_bullets"],
        *expl["confidence"]["reasons"],
    ]
    if expl.get("post_holiday_callout"):
        texts.append(expl["post_holiday_callout"])
    for peak in expl["peak_hours"]:
        texts.append(peak["full_text"])
    return texts


def _perturb_concept_to_comparable(
    day_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    concept: str,
) -> pd.DataFrame:
    """Replace one concept's features with the comparable-day hourly mean."""
    perturbed = day_df.copy()
    comp_by_hr = comp_df.groupby("hour")

    if concept == CONCEPT_WEATHER:
        weather_cols = [
            "forecast_temp",
            "forecast_hum",
            "forecast_windspeed",
            "forecast_weathersit",
            "temp_vs_7d_mean",
            "forecast_day_mean_temp",
            "forecast_day_rain_hours",
        ]
        for col in weather_cols:
            if col == "forecast_weathersit":
                hr_vals = comp_by_hr[col].median().round().astype(int)
                perturbed[col] = perturbed["hour"].map(hr_vals).astype(int)
            else:
                hr_vals = comp_by_hr[col].mean()
                perturbed[col] = perturbed["hour"].map(hr_vals).astype(float)
    elif concept == CONCEPT_RECENT:
        recent_cols = [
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
        ]
        for col in recent_cols:
            if col == "was_yesterday_holiday":
                perturbed[col] = 0
            else:
                hr_vals = comp_by_hr[col].mean()
                perturbed[col] = perturbed["hour"].map(hr_vals).astype(float)

    return perturbed


def run_faithfulness_audit(
    full_df: pd.DataFrame,
    daily_models_dir: Path,
    model_loader: Any = LightGBMForecaster.load,
    past_daily_mae: pd.Series | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate TreeSHAP additivity, counterfactual consistency, and plain-language safety."""
    test_days = pd.date_range(TEST_START, TEST_END, freq="D")
    baseline_model = SeasonalNaiveForecaster()

    best_explanations: list[dict[str, Any]] = []
    baseline_explanations: list[dict[str, Any]] = []

    max_add_err = 0.0
    max_clip_reconcile_err = 0.0
    raw_name_violations: list[dict[str, str]] = []

    wx_shap_deltas: list[float] = []
    wx_cf_deltas: list[float] = []
    rec_shap_deltas: list[float] = []
    rec_cf_deltas: list[float] = []

    for day in test_days:
        date_str = day.strftime("%Y-%m-%d")
        day_model = model_loader(daily_models_dir / f"{date_str}.joblib")
        day_start = day.normalize()
        day_end = day_start + pd.Timedelta(hours=23)
        day_df = full_df.loc[(full_df.index >= day_start) & (full_df.index <= day_end)]
        comp_df = get_comparable_reference_days(full_df, date_str, n_days=4)

        expl_best = explain_tree_model_day(
            day_model, full_df, date_str, past_daily_mae=past_daily_mae
        )
        expl_base = explain_baseline_day(
            baseline_model, full_df, date_str, past_daily_mae=past_daily_mae
        )
        best_explanations.append(expl_best)
        baseline_explanations.append(expl_base)

        max_add_err = max(max_add_err, float(expl_best["max_additivity_error"]))

        # Verify that sum(concept_deltas) + clipping_floor_adj_delta equals displayed total diff.
        _, day_clip = day_model.predict_day(day_df)
        _, comp_clip = day_model.predict_day(comp_df)
        comp_hours = comp_df["hour"].to_numpy(dtype=int)
        comp_clip_sum = sum(float(comp_clip[comp_hours == h].mean()) for h in range(24))
        exact_diff = float(day_clip.sum()) - comp_clip_sum
        reconciled = sum(expl_best["concept_deltas"].values()) + expl_best["clipping_floor_adj_delta"]
        max_clip_reconcile_err = max(max_clip_reconcile_err, abs(exact_diff - reconciled))

        # Comparable-baseline counterfactual checks for Weather Forecast & Recent Trend.
        _, orig_raw_pred = day_model.predict_day(day_df)
        # Use raw predictions for exact alignment with raw-unit TreeSHAP attributions.
        orig_raw, _ = day_model.predict_day(day_df)

        wx_pert_df = _perturb_concept_to_comparable(day_df, comp_df, CONCEPT_WEATHER)
        wx_pert_raw, _ = day_model.predict_day(wx_pert_df)
        wx_cf_deltas.append(float((orig_raw - wx_pert_raw).sum()))
        wx_shap_deltas.append(float(expl_best["concept_deltas"][CONCEPT_WEATHER]))

        rec_pert_df = _perturb_concept_to_comparable(day_df, comp_df, CONCEPT_RECENT)
        rec_pert_raw, _ = day_model.predict_day(rec_pert_df)
        rec_cf_deltas.append(float((orig_raw - rec_pert_raw).sum()))
        rec_shap_deltas.append(float(expl_best["concept_deltas"][CONCEPT_RECENT]))

        for model_tag, expl in (("best", expl_best), ("baseline", expl_base)):
            for txt in extract_all_operator_strings(expl):
                match = RAW_FEATURE_PATTERN.search(txt)
                if match:
                    raw_name_violations.append(
                        {"date": date_str, "model": model_tag, "token": match.group(0), "text": txt}
                    )

    def _pair_metrics(shap_list: list[float], cf_list: list[float], min_abs: float = 15.0) -> dict[str, Any]:
        s_arr = np.asarray(shap_list, dtype=float)
        c_arr = np.asarray(cf_list, dtype=float)
        active = np.abs(s_arr) >= min_abs
        if active.sum() > 0:
            sign_match = float(np.mean(np.sign(s_arr[active]) == np.sign(c_arr[active]))) * 100.0
        else:
            sign_match = 100.0
        corr = float(np.corrcoef(s_arr, c_arr)[0, 1]) if np.std(s_arr) > 0 and np.std(c_arr) > 0 else 1.0
        return {
            "n_days_tested": int(len(s_arr)),
            "n_active_days": int(active.sum()),
            "directional_consistency_pct": round(sign_match, 2),
            "pearson_r": round(corr, 4),
        }

    wx_metrics = _pair_metrics(wx_shap_deltas, wx_cf_deltas)
    rec_metrics = _pair_metrics(rec_shap_deltas, rec_cf_deltas)

    combined_s = np.array(wx_shap_deltas + rec_shap_deltas, dtype=float)
    combined_c = np.array(wx_cf_deltas + rec_cf_deltas, dtype=float)
    active_all = np.abs(combined_s) >= 15.0
    overall_sign = (
        float(np.mean(np.sign(combined_s[active_all]) == np.sign(combined_c[active_all]))) * 100.0
        if active_all.any()
        else 100.0
    )
    overall_r = float(np.corrcoef(combined_s, combined_c)[0, 1])

    report = {
        "max_raw_additivity_error": max_add_err,
        "max_clipping_reconciliation_error": max_clip_reconcile_err,
        "raw_feature_name_violations": len(raw_name_violations),
        "violation_examples": raw_name_violations[:5],
        "overall_directional_consistency_pct": round(overall_sign, 2),
        "overall_pearson_r": round(overall_r, 4),
        "weather_concept_validation": wx_metrics,
        "recent_trend_concept_validation": rec_metrics,
    }
    return report, best_explanations, baseline_explanations
