"""Model-faithful, plain-English explainability, uncertainty, and rebalancing engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CONCEPT_CALENDAR,
    CONCEPT_ORDER,
    CONCEPT_RECENT,
    CONCEPT_SEASON,
    CONCEPT_TREND,
    CONCEPT_WEATHER,
    FEATURE_TO_CONCEPT,
    WEEKDAY_NAMES,
    format_hour_12h,
    hum_to_pct,
    temp_to_celsius,
    weather_label,
    wind_to_kmh,
)
from src.models.base import BaseForecaster


def get_comparable_reference_days(
    full_df: pd.DataFrame,
    target_date: str,
    n_days: int = 4,
) -> pd.DataFrame:
    """Select the last N comparable non-holiday days matching target day-of-week strictly < D."""
    day_start = pd.Timestamp(target_date)
    day_row = full_df.loc[day_start]
    target_dow = int(day_row["dayofweek"])

    hist = full_df.loc[full_df.index < day_start].copy()
    hist["date_str"] = hist.index.strftime("%Y-%m-%d")
    daily = hist.groupby("date_str").agg(
        dayofweek=("dayofweek", "first"),
        is_holiday=("is_holiday", "first"),
        is_holiday_eve=("is_holiday_eve", "first"),
        obs_hours=("is_observed", "sum"),
    )
    candidates = daily[
        (daily["dayofweek"] == target_dow)
        & (daily["is_holiday"] == 0)
        & (daily["is_holiday_eve"] == 0)
        & (daily["obs_hours"] >= 20)
    ]
    if candidates.empty:
        # Broaden only to same workingday status if a weekday had no prior match.
        target_work = int(day_row["is_workingday"])
        daily["is_workingday"] = hist.groupby("date_str")["is_workingday"].first()
        candidates = daily[
            (daily["is_workingday"] == target_work)
            & (daily["is_holiday"] == 0)
            & (daily["obs_hours"] >= 20)
        ]

    chosen_dates = list(candidates.index[-n_days:])
    comp_df = hist[hist["date_str"].isin(chosen_dates)].drop(columns=["date_str"])
    return comp_df


def _describe_weather_brief(day_df: pd.DataFrame) -> str:
    mean_c = temp_to_celsius(day_df["forecast_temp"].mean())
    mean_hum = hum_to_pct(day_df["forecast_hum"].mean())
    worst_ws = int(day_df["forecast_weathersit"].quantile(0.75).round())
    rain_hrs = int((day_df["forecast_weathersit"] >= 3).sum())
    cond = weather_label(worst_ws)
    if rain_hrs >= 3:
        cond = f"{cond} ({rain_hrs}h wet weather)"
    return f"{mean_c:.0f} deg C, {mean_hum:.0f}% humidity, {cond}"


def _describe_hour_weather(row: pd.Series) -> str:
    c = temp_to_celsius(row["forecast_temp"])
    h = hum_to_pct(row["forecast_hum"])
    w = wind_to_kmh(row["forecast_windspeed"])
    cond = weather_label(row["forecast_weathersit"])
    return f"{c:.0f} deg C, {cond.lower()}, {h:.0f}% humidity, {w:.0f} km/h wind"


def _concept_reason_text(
    concept: str,
    delta_bikes: float,
    day_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    hour_row: pd.Series | None = None,
) -> str:
    """Turn a model-attributed concept delta into plain English without raw feature names."""
    direction = "higher" if delta_bikes >= 0 else "lower"

    if concept == CONCEPT_WEATHER:
        if hour_row is not None:
            wx = _describe_hour_weather(hour_row)
            return f"Weather forecast ({wx})"
        fc_c = temp_to_celsius(day_df["forecast_temp"].mean())
        comp_c = temp_to_celsius(comp_df["forecast_temp"].mean())
        rain_hrs = int((day_df["forecast_weathersit"] >= 3).sum())
        temp_diff = fc_c - comp_c
        if rain_hrs >= 3 and delta_bikes < 0:
            return f"Wet weather forecast ({fc_c:.0f} deg C with {rain_hrs}h of rain or snow)"
        if rain_hrs >= 3 and delta_bikes >= 0:
            return f"Milder temperatures offsetting brief wet weather ({fc_c:.0f} deg C, {rain_hrs}h rain)"
        if abs(temp_diff) >= 2.0:
            temp_word = "warmer" if temp_diff > 0 else "colder"
            return f"{temp_word.capitalize()} weather forecast ({fc_c:.0f} deg C vs. {comp_c:.0f} deg C typical)"
        return f"Forecasted weather conditions ({_describe_weather_brief(day_df)})"

    if concept == CONCEPT_CALENDAR:
        if int(day_df["is_holiday"].iloc[0]) == 1:
            return "Public holiday schedule replacing normal weekday commuting"
        if int(day_df["is_holiday_eve"].iloc[0]) == 1:
            return "Holiday-eve schedule reducing normal office commuting"
        is_work = int(day_df["is_workingday"].iloc[0]) == 1
        return "Weekday commuter schedule" if is_work else "Weekend leisure schedule"

    if concept == CONCEPT_RECENT:
        if int(day_df["was_yesterday_holiday"].iloc[0]) == 1:
            return "Yesterday's holiday dip pulling down recent ridership momentum"
        word = "stronger" if delta_bikes >= 0 else "softer"
        return f"{word.capitalize()} ridership momentum over the past 1 to 4 weeks"

    if concept == CONCEPT_SEASON:
        return "Late-autumn / winter daylight and seasonal calendar effects"

    if concept == CONCEPT_TREND:
        if delta_bikes >= 0:
            return "Multi-month ridership growth trend"
        return "Late-year seasonal trend adjustment"

    return concept


def assess_forecast_confidence(
    full_df: pd.DataFrame,
    target_date: str,
    past_daily_mae: pd.Series | None = None,
) -> dict[str, Any]:
    """Score forecast reliability strictly from inputs known at D-1 23:00."""
    day_start = pd.Timestamp(target_date)
    day_end = day_start + pd.Timedelta(hours=23)
    train_df = full_df.loc[(full_df.index < day_start) & full_df["is_observed"]]
    day_df = full_df.loc[(full_df.index >= day_start) & (full_df.index <= day_end)]

    reasons: list[str] = []
    severity = 0  # 0 = High, 1 = Moderate, 2+ = Low

    is_hol = int(day_df["is_holiday"].iloc[0]) == 1
    is_eve = int(day_df["is_holiday_eve"].iloc[0]) == 1
    was_yest_hol = int(day_df["was_yesterday_holiday"].iloc[0]) == 1

    if is_hol:
        severity += 2
        reasons.append(
            "Today is a major public holiday, a rare calendar regime seen only once per year in training history."
        )
    if is_eve:
        severity += 2
        reasons.append(
            "Today is the eve of a major holiday, when many offices close early even though standard calendars list it as a workday."
        )
    if was_yest_hol:
        severity += 1
        reasons.append(
            "Yesterday was a public holiday, so recent-day ridership signals reflect holiday travel rather than a typical workday."
        )

    # Check extreme weather strictly against prior training percentiles.
    rain_hrs = int((day_df["forecast_weathersit"] >= 3).sum())
    max_ws = int(day_df["forecast_weathersit"].max())
    day_mean_temp = float(day_df["forecast_temp"].mean())
    day_max_wind = float(day_df["forecast_windspeed"].max())

    train_daily_temp = train_df["actual_temp"].resample("D").mean().dropna()
    train_daily_wind = train_df["actual_windspeed"].resample("D").max().dropna()
    temp_p05 = float(train_daily_temp.quantile(0.05))
    wind_p95 = float(train_daily_wind.quantile(0.95))

    if max_ws >= 4 or rain_hrs >= 4:
        severity += 2
        reasons.append(
            f"Severe weather forecast ({rain_hrs} hours of rain or snow), which causes sharp, hard-to-time ridership drops."
        )
    elif rain_hrs >= 1:
        severity += 1
        reasons.append(
            f"Light rain or snow is expected during {rain_hrs} hour(s) of the day."
        )

    if day_mean_temp < temp_p05:
        severity += 1
        reasons.append(
            f"Unusually cold forecast ({temp_to_celsius(day_mean_temp):.0f} deg C, among the coldest 5% of days)."
        )
    if day_max_wind > wind_p95:
        severity += 1
        reasons.append("Unusually strong wind gusts are in the forecast.")

    # Standardized out-of-distribution check on forecast-time daily summary features.
    daily_train = pd.DataFrame(
        {
            "t": train_df["forecast_temp"].resample("D").mean(),
            "h": train_df["forecast_hum"].resample("D").mean(),
            "w": train_df["forecast_windspeed"].resample("D").mean(),
        }
    ).dropna()
    if len(daily_train) > 30:
        means = daily_train.mean()
        stds = daily_train.std().replace(0.0, 1.0)
        z_train = np.sqrt(((daily_train - means) / stds).pow(2).mean(axis=1))
        z_day_vec = np.array(
            [
                (float(day_df["forecast_temp"].mean()) - means["t"]) / stds["t"],
                (float(day_df["forecast_hum"].mean()) - means["h"]) / stds["h"],
                (float(day_df["forecast_windspeed"].mean()) - means["w"]) / stds["w"],
            ]
        )
        z_day = float(np.sqrt(np.mean(z_day_vec**2)))
        if z_day > float(z_train.quantile(0.95)):
            severity += 1
            reasons.append("Tomorrow's weather combination sits outside 95% of historical days.")

    if past_daily_mae is not None and not past_daily_mae.empty:
        past_only = past_daily_mae.loc[past_daily_mae.index < target_date]
        if len(past_only) >= 14:
            recent_7d = float(past_only.iloc[-7:].mean())
            hist_med = float(past_only.median())
            if hist_med > 0 and recent_7d > 1.45 * hist_med:
                severity += 1
                reasons.append(
                    "Model forecast errors over the past 7 days have been higher than usual."
                )

    if severity >= 2:
        level = "Low"
    elif severity == 1:
        level = "Moderate"
    else:
        level = "High"
        reasons.append(
            "Normal calendar day with typical seasonal weather and steady recent ridership patterns."
        )

    return {
        "level": level,
        "reasons": reasons,
        "is_holiday": is_hol,
        "is_holiday_eve": is_eve,
        "was_yesterday_holiday": was_yest_hol,
        "rain_hours": rain_hrs,
    }


def build_rebalancing_recommendation(
    day_df: pd.DataFrame,
    pred_clip: np.ndarray,
    confidence: dict[str, Any],
) -> str:
    """Translate hourly forecast peaks and confidence tier into concrete truck staging advice."""
    top_idx = np.argsort(pred_clip)[::-1][:3]
    top_hours = sorted(int(h) for h in top_idx)
    morning_peaks = [h for h in top_idx if 6 <= h <= 10]
    evening_peaks = [h for h in top_idx if 16 <= h <= 20]
    peak_hr = int(top_idx[0])
    peak_val = int(round(pred_clip[peak_hr]))

    if morning_peaks and evening_peaks:
        am_hr = int(morning_peaks[0])
        pm_hr = int(evening_peaks[0])
        am_val = int(round(pred_clip[am_hr]))
        pm_val = int(round(pred_clip[pm_hr]))
        stage_am = format_hour_12h(max(0, am_hr - 1))
        stage_pm = format_hour_12h(max(0, pm_hr - 2))
        advice = (
            f"Two-wave commuter day: pre-position bikes at residential and transit hubs by {stage_am} "
            f"ahead of the {format_hour_12h(am_hr)} rush (~{am_val:,} rentals/hr). "
            f"Begin shifting bikes out of downtown docks by {stage_pm} before the {format_hour_12h(pm_hr)} return peak (~{pm_val:,} rentals/hr)."
        )
    else:
        window_start = format_hour_12h(max(0, min(top_hours) - 1))
        advice = (
            f"Single midday demand wave peaking around {format_hour_12h(peak_hr)} (~{peak_val:,} rentals/hr). "
            f"Complete primary rebalancing into parks, retail corridors, and central stations before {window_start}."
        )

    if confidence["level"] == "Low":
        advice += (
            " Because forecast confidence is low today, hold back one flexible standby truck to respond "
            "to live dock levels rather than committing full commuter-capacity staging."
        )
    elif confidence["level"] == "Moderate":
        advice += " Monitor morning dock utilization closely in case weather or post-holiday travel shifts demand."

    return advice


def explain_tree_model_day(
    day_model: Any,
    full_df: pd.DataFrame,
    target_date: str,
    past_daily_mae: pd.Series | None = None,
) -> dict[str, Any]:
    """Produce contrastive raw-unit TreeSHAP explanations for day D and its top 3 peak hours."""
    day_start = pd.Timestamp(target_date)
    day_end = day_start + pd.Timedelta(hours=23)
    day_df = full_df.loc[(full_df.index >= day_start) & (full_df.index <= day_end)]
    comp_df = get_comparable_reference_days(full_df, target_date, n_days=4)

    day_raw, day_clip = day_model.predict_day(day_df)
    comp_raw, comp_clip = day_model.predict_day(comp_df)

    day_shap, phi_0 = day_model.explain_rows(day_df)
    comp_shap, _ = day_model.explain_rows(comp_df)

    # Verify exact TreeSHAP additivity on raw model outputs.
    max_add_err = float(np.max(np.abs(day_raw - (phi_0 + day_shap.sum(axis=1)))))

    feature_cols = list(day_model.feature_cols)
    concept_indices: dict[str, list[int]] = {c: [] for c in CONCEPT_ORDER}
    for col_idx, col_name in enumerate(feature_cols):
        concept_indices[FEATURE_TO_CONCEPT[col_name]].append(col_idx)

    # Build 24 x 5 concept matrices for day D and the 4-day comparable average.
    day_concept = np.zeros((24, len(CONCEPT_ORDER)), dtype=float)
    comp_concept = np.zeros((24, len(CONCEPT_ORDER)), dtype=float)
    comp_hours = comp_df["hour"].to_numpy(dtype=int)

    for c_idx, concept in enumerate(CONCEPT_ORDER):
        cols = concept_indices[concept]
        if not cols:
            continue
        day_concept[:, c_idx] = day_shap[:, cols].sum(axis=1)
        comp_vals_all = comp_shap[:, cols].sum(axis=1)
        for h in range(24):
            mask_h = comp_hours == h
            comp_concept[h, c_idx] = float(comp_vals_all[mask_h].mean()) if mask_h.any() else 0.0

    # Average comparable-day hourly raw/clipped baselines.
    comp_raw_hr = np.array([float(comp_raw[comp_hours == h].mean()) for h in range(24)])
    comp_clip_hr = np.array([float(comp_clip[comp_hours == h].mean()) for h in range(24)])

    delta_concept_hr = day_concept - comp_concept
    delta_concept_day = {
        concept: float(delta_concept_hr[:, idx].sum())
        for idx, concept in enumerate(CONCEPT_ORDER)
    }

    day_clip_adj = float((day_clip - day_raw).sum())
    comp_clip_adj = float((comp_clip - comp_raw).sum() / max(len(comp_df) / 24.0, 1.0))
    delta_clip_day = day_clip_adj - comp_clip_adj

    pred_total = float(day_clip.sum())
    comp_total = float(comp_clip_hr.sum())
    total_diff = pred_total - comp_total

    dow_name = WEEKDAY_NAMES[int(day_df["dayofweek"].iloc[0])]
    date_nice = day_start.strftime("%A, %b %d, %Y")
    comp_dates = sorted(set(comp_df.index.strftime("%b %d")))

    # Sort drivers by absolute impact; exclude negligible (<5 bike) noise from prose.
    sorted_drivers = sorted(delta_concept_day.items(), key=lambda kv: abs(kv[1]), reverse=True)
    driver_bullets: list[str] = []
    for concept, val in sorted_drivers:
        if abs(val) < 8.0:
            continue
        reason = _concept_reason_text(concept, val, day_df, comp_df)
        sign = "+" if val >= 0 else "-"
        driver_bullets.append(f"{reason}: {sign}{abs(round(val)):,} rentals")

    if abs(delta_clip_day) >= 5.0:
        sign = "+" if delta_clip_day >= 0 else "-"
        driver_bullets.append(
            f"Overnight non-negative demand floor adjustment: {sign}{abs(round(delta_clip_day)):,} rentals"
        )

    diff_word = "more" if total_diff >= 0 else "fewer"
    day_summary = (
        f"For {date_nice}, the model forecasts **{round(pred_total):,} total rentals**, "
        f"which is **{abs(round(total_diff)):,} {diff_word}** than a typical recent {dow_name} "
        f"({round(comp_total):,} rentals across {', '.join(comp_dates)})."
    )

    confidence = assess_forecast_confidence(full_df, target_date, past_daily_mae=past_daily_mae)
    post_holiday_callout: str | None = None
    if confidence["was_yesterday_holiday"]:
        recent_delta = delta_concept_day.get(CONCEPT_RECENT, 0.0)
        if recent_delta < -10.0:
            post_holiday_callout = (
                f"Post-Holiday Carryover Notice: Yesterday was a public holiday, which pulls the model's "
                f"recent-ridership momentum signal down by about {abs(round(recent_delta)):,} rentals today."
            )

    # Top 3 peak hours with Two-Part Anchored explanation (Peak Driver + Tomorrow's Delta).
    top3_hours = [int(h) for h in np.argsort(day_clip)[::-1][:3]]
    peak_explanations: list[dict[str, Any]] = []
    cal_idx = CONCEPT_ORDER.index(CONCEPT_CALENDAR)

    for rank, h in enumerate(top3_hours, start=1):
        hr_pred = float(day_clip[h])
        hr_comp = float(comp_clip_hr[h])
        hr_diff = hr_pred - hr_comp
        hr_label = format_hour_12h(h)

        # Part 1: Why this hour is a peak overall (global schedule/commute lift vs average hour).
        sched_lift = float(comp_concept[h, cal_idx])
        is_work = int(day_df["is_workingday"].iloc[h]) == 1
        is_hol = int(day_df["is_holiday"].iloc[h]) == 1
        if is_hol:
            peak_pattern = "Holiday midday leisure travel"
        elif is_work and 6 <= h <= 10:
            peak_pattern = "Weekday morning commute rush"
        elif is_work and 16 <= h <= 20:
            peak_pattern = "Weekday evening commute rush"
        elif not is_work and 10 <= h <= 17:
            peak_pattern = "Weekend midday leisure riding"
        else:
            peak_pattern = "Time-of-day riding schedule"

        part1 = (
            f"{peak_pattern} pushes a typical {dow_name} at {hr_label} to about "
            f"{round(hr_comp):,} rentals ({'+' if sched_lift >= 0 else '-'}{abs(round(sched_lift)):,} "
            f"from schedule timing vs. an average hour)."
        )

        # Part 2: Why tomorrow differs from that typical comparable hour.
        hr_row = day_df.iloc[h]
        hr_deltas = [
            (CONCEPT_ORDER[c_i], float(delta_concept_hr[h, c_i]))
            for c_i in range(len(CONCEPT_ORDER))
        ]
        hr_deltas.sort(key=lambda kv: abs(kv[1]), reverse=True)
        top_hr_reasons = []
        for concept, d_val in hr_deltas[:2]:
            if abs(d_val) < 3.0:
                continue
            r_text = _concept_reason_text(concept, d_val, day_df, comp_df, hour_row=hr_row)
            sign = "+" if d_val >= 0 else "-"
            top_hr_reasons.append(f"{r_text} ({sign}{abs(round(d_val)):,})")

        if abs(hr_diff) < 5.0:
            part2 = f"Tomorrow's {hr_label} closely matches that typical level."
        else:
            d_word = "higher" if hr_diff >= 0 else "lower"
            reasons_joined = "; ".join(top_hr_reasons) if top_hr_reasons else "small combined shifts"
            part2 = (
                f"Tomorrow is {abs(round(hr_diff)):,} rentals {d_word} than typical: {reasons_joined}."
            )

        peak_explanations.append(
            {
                "rank": rank,
                "hour": h,
                "hour_label": hr_label,
                "expected_rentals": round(hr_pred),
                "typical_rentals": round(hr_comp),
                "delta_vs_typical": round(hr_diff),
                "peak_driver_text": part1,
                "delta_driver_text": part2,
                "full_text": f"{part1} {part2}",
            }
        )

    rebalancing = build_rebalancing_recommendation(day_df, day_clip, confidence)

    return {
        "model_name": day_model.name,
        "date": target_date,
        "weather_brief": _describe_weather_brief(day_df),
        "predicted_total": round(pred_total),
        "typical_total": round(comp_total),
        "delta_vs_typical": round(total_diff),
        "clipping_floor_adj_delta": round(delta_clip_day, 2),
        "max_additivity_error": max_add_err,
        "day_summary": day_summary,
        "driver_bullets": driver_bullets,
        "concept_deltas": delta_concept_day,
        "confidence": confidence,
        "post_holiday_callout": post_holiday_callout,
        "peak_hours": peak_explanations,
        "rebalancing_advice": rebalancing,
    }


def explain_baseline_day(
    baseline_model: BaseForecaster,
    full_df: pd.DataFrame,
    target_date: str,
    past_daily_mae: pd.Series | None = None,
) -> dict[str, Any]:
    """Generate a faithful explanation mirroring exactly how Seasonal Naive (t - 168h) works."""
    day_start = pd.Timestamp(target_date)
    day_end = day_start + pd.Timedelta(hours=23)
    day_df = full_df.loc[(full_df.index >= day_start) & (full_df.index <= day_end)]
    comp_df = get_comparable_reference_days(full_df, target_date, n_days=4)

    _, pred_clip = baseline_model.predict_day(day_df)
    last_week_date = (day_start - pd.Timedelta(days=7)).strftime("%A, %b %d, %Y")
    last_week_start = day_start - pd.Timedelta(days=7)
    last_week_end = last_week_start + pd.Timedelta(hours=23)
    lw_df = full_df.loc[(full_df.index >= last_week_start) & (full_df.index <= last_week_end)]

    comp_hours = comp_df["hour"].to_numpy(dtype=int)
    comp_cnt = comp_df["cnt"].to_numpy(dtype=float)
    comp_hr_mean = np.array([float(np.nanmean(comp_cnt[comp_hours == h])) for h in range(24)])

    pred_total = float(pred_clip.sum())
    comp_total = float(comp_hr_mean.sum())
    total_diff = pred_total - comp_total
    dow_name = WEEKDAY_NAMES[int(day_df["dayofweek"].iloc[0])]

    lw_wx = _describe_weather_brief(lw_df) if not lw_df.empty else "last week's conditions"
    tm_wx = _describe_weather_brief(day_df)

    diff_word = "more" if total_diff >= 0 else "fewer"
    day_summary = (
        f"This baseline forecasts **{round(pred_total):,} rentals** solely by repeating the exact "
        f"hour-by-hour counts recorded 7 days ago on {last_week_date} ({abs(round(total_diff)):,} "
        f"{diff_word} than the 4-week {dow_name} average of {round(comp_total):,})."
    )

    driver_bullets = [
        f"Direct 7-day copy from {last_week_date} (when weather was {lw_wx})",
        f"Weather forecast ignored: does not adjust for tomorrow's forecast ({tm_wx})",
        "Calendar changes ignored: does not adjust for public holidays or holiday-eve commuting drops",
    ]

    confidence = assess_forecast_confidence(full_df, target_date, past_daily_mae=past_daily_mae)
    if confidence["level"] == "High" and (
        int(day_df["forecast_weathersit"].max()) >= 3
        or abs(
            temp_to_celsius(day_df["forecast_temp"].mean())
            - temp_to_celsius(lw_df["actual_temp"].mean())
        )
        >= 4.0
    ):
        confidence["level"] = "Moderate"
        confidence["reasons"].append(
            "Tomorrow's weather differs noticeably from 7 days ago, which this baseline cannot see."
        )

    top3_hours = [int(h) for h in np.argsort(pred_clip)[::-1][:3]]
    peak_explanations: list[dict[str, Any]] = []
    for rank, h in enumerate(top3_hours, start=1):
        hr_pred = float(pred_clip[h])
        hr_comp = float(comp_hr_mean[h])
        hr_diff = hr_pred - hr_comp
        hr_label = format_hour_12h(h)
        d_word = "higher" if hr_diff >= 0 else "lower"
        text = (
            f"Repeats the {round(hr_pred):,} rentals observed at {hr_label} on {last_week_date} "
            f"({abs(round(hr_diff)):,} {d_word} than the 4-week {dow_name} average of {round(hr_comp):,}). "
            f"No weather or holiday adjustment is applied."
        )
        peak_explanations.append(
            {
                "rank": rank,
                "hour": h,
                "hour_label": hr_label,
                "expected_rentals": round(hr_pred),
                "typical_rentals": round(hr_comp),
                "delta_vs_typical": round(hr_diff),
                "peak_driver_text": text,
                "delta_driver_text": "Copied directly from 7 days earlier.",
                "full_text": text,
            }
        )

    rebalancing = build_rebalancing_recommendation(day_df, pred_clip, confidence)

    return {
        "model_name": baseline_model.name,
        "date": target_date,
        "weather_brief": tm_wx,
        "predicted_total": round(pred_total),
        "typical_total": round(comp_total),
        "delta_vs_typical": round(total_diff),
        "clipping_floor_adj_delta": 0.0,
        "max_additivity_error": 0.0,
        "day_summary": day_summary,
        "driver_bullets": driver_bullets,
        "concept_deltas": {CONCEPT_RECENT: total_diff},
        "confidence": confidence,
        "post_holiday_callout": None,
        "peak_hours": peak_explanations,
        "rebalancing_advice": rebalancing,
    }


def run_live_counterfactual(
    full_df: pd.DataFrame,
    target_date: str,
    model_choice: str,
    temp_delta_c: float = 0.0,
    weather_override: int | None = None,
    holiday_override: bool | None = None,
    tree_model: Any | None = None,
    baseline_model: BaseForecaster | None = None,
) -> dict[str, Any]:
    """Run a live counterfactual what-if prediction on the active model for Tab 2 verification."""
    day_start = pd.Timestamp(target_date)
    day_end = day_start + pd.Timedelta(hours=23)
    orig_df = full_df.loc[(full_df.index >= day_start) & (full_df.index <= day_end)].copy()
    mod_df = orig_df.copy()

    if abs(temp_delta_c) > 1e-6:
        delta_norm = temp_delta_c / 41.0
        mod_df["forecast_temp"] = np.clip(mod_df["forecast_temp"] + delta_norm, 0.0, 1.0)
        mod_df["temp_vs_7d_mean"] = mod_df["temp_vs_7d_mean"] + delta_norm
        mod_df["forecast_day_mean_temp"] = float(mod_df["forecast_temp"].mean())

    if weather_override is not None:
        mod_df["forecast_weathersit"] = int(weather_override)
        mod_df["forecast_day_rain_hours"] = float((mod_df["forecast_weathersit"] >= 3).sum())

    if holiday_override is not None:
        hol_val = 1 if holiday_override else 0
        mod_df["is_holiday"] = hol_val
        mod_df["is_workingday"] = ((mod_df["dayofweek"] < 5) & (hol_val == 0)).astype(int)

    if model_choice == "baseline":
        if baseline_model is None:
            raise ValueError("baseline_model must be provided for baseline counterfactuals.")
        _, orig_clip = baseline_model.predict_day(orig_df)
        _, mod_clip = baseline_model.predict_day(mod_df)
    else:
        if tree_model is None:
            raise ValueError("tree_model must be provided for best-model counterfactuals.")
        _, orig_clip = tree_model.predict_day(orig_df)
        _, mod_clip = tree_model.predict_day(mod_df)

    return {
        "hours": orig_df["hour"].to_numpy(dtype=int),
        "orig_pred": orig_clip,
        "mod_pred": mod_clip,
        "orig_total": float(orig_clip.sum()),
        "mod_total": float(mod_clip.sum()),
        "delta_total": float(mod_clip.sum() - orig_clip.sum()),
    }
