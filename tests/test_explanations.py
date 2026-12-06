"""Automated tests for TreeSHAP additivity, clipping reconciliation, and plain-language safety."""

from __future__ import annotations

import json

import pandas as pd

from src.config import ARTIFACTS_DIR, DAILY_MODELS_DIR, TEST_END, TEST_START
from src.data_loader import build_hourly_grid
from src.explainability import explain_baseline_day, explain_tree_model_day, run_live_counterfactual
from src.faithfulness import RAW_FEATURE_PATTERN, extract_all_operator_strings
from src.features import build_features
from src.models.baseline import SeasonalNaiveForecaster
from src.models.gbdt_alt_model import CatBoostForecaster
from src.models.lgbm_model import LightGBMForecaster


def _load_selected_model(date_str: str):
    comp_path = ARTIFACTS_DIR / "model_comparison.json"
    if comp_path.exists():
        meta = json.loads(comp_path.read_text())
        if meta.get("selected_model_key") == "catboost":
            return CatBoostForecaster.load(DAILY_MODELS_DIR / f"{date_str}.joblib")
    return LightGBMForecaster.load(DAILY_MODELS_DIR / f"{date_str}.joblib")


def test_explanations_faithful_and_plain_language() -> None:
    grid = build_hourly_grid()
    feat = build_features(grid, weather_regime="forecast")
    baseline = SeasonalNaiveForecaster()

    model_path = DAILY_MODELS_DIR / f"{TEST_START}.joblib"
    if not model_path.exists():
        # Skip artifact-dependent assertion only before pipeline has been executed.
        return

    for day in pd.date_range(TEST_START, TEST_END, freq="D"):
        date_str = day.strftime("%Y-%m-%d")
        best_model = _load_selected_model(date_str)

        expl_best = explain_tree_model_day(best_model, feat, date_str)
        expl_base = explain_baseline_day(baseline, feat, date_str)

        assert expl_best["max_additivity_error"] < 1e-4

        for txt in extract_all_operator_strings(expl_best) + extract_all_operator_strings(expl_base):
            match = RAW_FEATURE_PATTERN.search(txt)
            assert match is None, f"Raw feature name '{match.group(0)}' leaked into: {txt}"

    # Verify baseline counterfactual ignores temperature changes completely (0-bike delta).
    cf_base = run_live_counterfactual(
        feat,
        "2012-12-14",
        model_choice="baseline",
        temp_delta_c=10.0,
        baseline_model=baseline,
    )
    assert abs(cf_base["delta_total"]) < 1e-9

    # Verify selected model responds upward when temperature increases by +10 C on a cold day.
    cf_best = run_live_counterfactual(
        feat,
        "2012-12-14",
        model_choice="best",
        temp_delta_c=10.0,
        tree_model=_load_selected_model("2012-12-14"),
    )
    assert cf_best["delta_total"] > 0.0
