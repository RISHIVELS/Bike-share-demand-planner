"""Streamlit Bike-Share Demand Planner with model-faithful plain-language explanations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, DAILY_MODELS_DIR, format_hour_12h  # noqa: E402
from src.data_loader import build_hourly_grid  # noqa: E402
from src.explainability import run_live_counterfactual  # noqa: E402
from src.features import build_features  # noqa: E402
from src.models.baseline import SeasonalNaiveForecaster  # noqa: E402
from src.models.gbdt_alt_model import CatBoostForecaster  # noqa: E402
from src.models.lgbm_model import LightGBMForecaster  # noqa: E402

st.set_page_config(
    page_title="Bike-Share Demand Planner",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-contrast, video-readable typography and clean card styles.
st.markdown(
    """
    <style>
    .block-container { padding-top: 3.75rem; padding-bottom: 2.5rem; }
    button[data-baseweb="tab"] { font-size: 1rem; font-weight: 600; padding: 0.5rem 0.75rem; }
    .metric-card {
        background: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.6rem;
    }
    .advice-card {
        background: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-left: 5px solid #0D9488;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        font-size: 1.02rem;
        line-height: 1.55;
    }
    .peak-card {
        background: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
    }
    .conf-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_artifacts():
    pred_df = pd.read_parquet(ARTIFACTS_DIR / "test_predictions.parquet")
    comp_meta = json.loads((ARTIFACTS_DIR / "model_comparison.json").read_text())
    tuning_meta = json.loads((ARTIFACTS_DIR / "tuning_results.json").read_text())
    faith_meta = json.loads((ARTIFACTS_DIR / "faithfulness_report.json").read_text())
    expl_best = {item["date"]: item for item in json.loads((ARTIFACTS_DIR / "explanations_best.json").read_text())}
    expl_base = {item["date"]: item for item in json.loads((ARTIFACTS_DIR / "explanations_baseline.json").read_text())}

    grid_df = build_hourly_grid()
    feat_df = build_features(grid_df, weather_regime="forecast")
    return pred_df, comp_meta, tuning_meta, faith_meta, expl_best, expl_base, feat_df


@st.cache_resource(show_spinner=False)
def load_day_model(date_str: str, selected_key: str):
    path = DAILY_MODELS_DIR / f"{date_str}.joblib"
    if selected_key == "catboost":
        return CatBoostForecaster.load(path)
    return LightGBMForecaster.load(path)


def _confidence_badge_html(level: str) -> str:
    palette = {
        "High": ("#DCFCE7", "#166534"),
        "Moderate": ("#FEF3C7", "#92400E"),
        "Low": ("#FEE2E2", "#991B1B"),
    }
    bg, fg = palette.get(level, ("#E2E8F0", "#0F172A"))
    return f'<span class="conf-pill" style="background:{bg}; color:{fg};">{level} Confidence</span>'


def main() -> None:
    if not (ARTIFACTS_DIR / "test_predictions.parquet").exists():
        st.error(
            "Pipeline artifacts were not found. Run `python -m src.run_pipeline` first to generate forecasts and explanations."
        )
        return

    pred_df, comp_meta, tuning_meta, faith_meta, expl_best_map, expl_base_map, feat_df = load_artifacts()
    selected_key = comp_meta["selected_model_key"]
    selected_name = comp_meta["selected_model_name"]

    available_dates = sorted(pred_df["date"].unique())
    min_date = pd.Timestamp(available_dates[0]).date()
    max_date = pd.Timestamp(available_dates[-1]).date()

    if "picked_date" not in st.session_state:
        st.session_state["picked_date"] = pd.Timestamp("2012-12-14").date()

    # Sidebar controls.
    st.sidebar.title("🚲 Demand Planner")
    st.sidebar.caption("24-Hour-Ahead Operations Console (Dec 2012 Test)")

    st.sidebar.markdown("**Quick Demo Dates**")
    c1, c2 = st.sidebar.columns(2)
    if c1.button("Normal (Dec 14)", use_container_width=True):
        st.session_state["picked_date"] = pd.Timestamp("2012-12-14").date()
    if c2.button("Holiday (Dec 25)", use_container_width=True):
        st.session_state["picked_date"] = pd.Timestamp("2012-12-25").date()
    if st.sidebar.button("Storm + Post-Holiday (Dec 26)", use_container_width=True):
        st.session_state["picked_date"] = pd.Timestamp("2012-12-26").date()

    picked_date = st.sidebar.date_input(
        "Forecast Date",
        value=st.session_state["picked_date"],
        min_value=min_date,
        max_value=max_date,
    )
    st.session_state["picked_date"] = picked_date
    date_str = picked_date.strftime("%Y-%m-%d")

    model_options = {
        f"{selected_name} (Best)": "best",
        "Seasonal Naive (Last Week Baseline)": "baseline",
    }
    chosen_label = st.sidebar.radio("Active Model", list(model_options.keys()))
    model_choice = model_options[chosen_label]

    models_by_key = {m["model_key"]: m for m in comp_meta["models"]}
    best_stats = models_by_key[selected_key]
    base_stats = models_by_key["baseline"]
    active_stats = best_stats if model_choice == "best" else base_stats

    day_rows = pred_df[pred_df["date"] == date_str].sort_values("hour")
    active_col = "pred_best" if model_choice == "best" else "pred_baseline"
    day_obs = day_rows[day_rows["is_observed"]]
    day_mae = float((day_obs["actual"] - day_obs[active_col]).abs().mean()) if not day_obs.empty else 0.0

    st.sidebar.markdown("---")
    st.sidebar.subheader("28-Day Test Error Summary")
    m1, m2 = st.sidebar.columns(2)
    m1.metric("Test MAE", f"{active_stats['test_mae']:.1f}")
    m2.metric("Test RMSE", f"{active_stats['test_rmse']:.1f}")

    if model_choice == "best":
        mae_gain = (base_stats["test_mae"] - best_stats["test_mae"]) / base_stats["test_mae"] * 100.0
        st.sidebar.success(f"{mae_gain:.1f}% lower MAE than Seasonal Naive")
    else:
        st.sidebar.info("Baseline reference (repeats same hour 7 days earlier)")
    st.sidebar.metric(f"Selected Day MAE ({date_str})", f"{day_mae:.1f} bikes/hr")

    expl = expl_best_map[date_str] if model_choice == "best" else expl_base_map[date_str]

    tab1, tab2, tab3 = st.tabs(
        [
            "Daily Demand Planner",
            "Verify Explanations (What-If)",
            "Model Comparison & Tuning",
        ]
    )

    with tab1:
        conf = expl["confidence"]
        head_left, head_right = st.columns([3, 1])
        with head_left:
            st.title(f"Hourly Forecast: {pd.Timestamp(date_str).strftime('%A, %B %d, %Y')}")
            st.caption(
                f"Active Model: **{expl['model_name']}**  |  24h Weather Forecast: **{expl['weather_brief']}**"
            )
        with head_right:
            st.markdown(
                f"<div style='text-align:right; padding-top:1.2rem;'>{_confidence_badge_html(conf['level'])}</div>",
                unsafe_allow_html=True,
            )

        if conf["level"] == "Low":
            st.error("**Lower Forecast Reliability:** " + " ".join(conf["reasons"]))
        elif conf["level"] == "Moderate":
            st.warning("**Moderate Forecast Uncertainty:** " + " ".join(conf["reasons"]))

        if expl.get("post_holiday_callout"):
            st.info(expl["post_holiday_callout"])

        # Top KPI strip.
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Predicted Day Total", f"{expl['predicted_total']:,} bikes")
        actual_total = int(round(day_obs["actual"].sum())) if not day_obs.empty else 0
        k2.metric("Actual Day Total", f"{actual_total:,} bikes")
        k3.metric("Typical Comparable Day", f"{expl['typical_total']:,} bikes")
        delta_sign = "+" if expl["delta_vs_typical"] >= 0 else ""
        k4.metric("vs. Typical Day", f"{delta_sign}{expl['delta_vs_typical']:,} bikes")

        # 24-hour Predicted vs Actual Plotly chart.
        fig = go.Figure()
        hours_labels = [format_hour_12h(int(h)) for h in day_rows["hour"]]
        hours_int = day_rows["hour"].to_numpy(dtype=int)

        if model_choice == "best":
            fig.add_trace(
                go.Scatter(
                    x=hours_int,
                    y=day_rows["pred_p90"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=hours_int,
                    y=day_rows["pred_p10"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(13, 148, 136, 0.16)",
                    name="80% Uncertainty Band",
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=hours_int,
                y=day_rows["actual"],
                mode="lines+markers",
                name="Actual Rentals",
                line=dict(color="#2563EB", width=3),
                marker=dict(size=6),
            )
        )
        pred_color = "#0D9488" if model_choice == "best" else "#EA580C"
        fig.add_trace(
            go.Scatter(
                x=hours_int,
                y=day_rows[active_col],
                mode="lines+markers",
                name=f"Forecast ({expl['model_name']})",
                line=dict(color=pred_color, width=3, dash="solid" if model_choice == "best" else "dash"),
                marker=dict(size=6),
            )
        )

        peak_hrs = [p["hour"] for p in expl["peak_hours"]]
        peak_vals = [float(day_rows.loc[day_rows["hour"] == h, active_col].iloc[0]) for h in peak_hrs]
        fig.add_trace(
            go.Scatter(
                x=peak_hrs,
                y=peak_vals,
                mode="markers",
                name="Top 3 Peak Hours",
                marker=dict(color="#F59E0B", size=14, symbol="star", line=dict(color="#78350F", width=1.2)),
            )
        )

        fig.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(
                title="Hour of Day",
                tickmode="array",
                tickvals=list(range(0, 24, 3)),
                ticktext=[format_hour_12h(h) for h in range(0, 24, 3)],
                tickfont=dict(size=13),
                gridcolor="rgba(148, 163, 184, 0.25)",
            ),
            yaxis=dict(
                title="Bike Rentals / Hour",
                tickfont=dict(size=13),
                gridcolor="rgba(148, 163, 184, 0.25)",
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=13)),
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Peak Hours Table + Rebalancing Advice.
        col_peaks, col_advice = st.columns([1.15, 1.0])
        with col_peaks:
            st.subheader("Top 3 Peak Hours")
            peak_table = pd.DataFrame(
                [
                    {
                        "Rank": f"#{p['rank']}",
                        "Hour": p["hour_label"],
                        "Expected Rentals": f"{p['expected_rentals']:,}",
                        "Typical Day": f"{p['typical_rentals']:,}",
                        "Difference": f"{'+' if p['delta_vs_typical'] >= 0 else ''}{p['delta_vs_typical']:,}",
                    }
                    for p in expl["peak_hours"]
                ]
            )
            st.dataframe(peak_table, hide_index=True, use_container_width=True)

        with col_advice:
            st.subheader("Operator Rebalancing Action")
            st.markdown(f'<div class="advice-card">{expl["rebalancing_advice"]}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("Plain-Language Forecast Explanation")
        exp_left, exp_right = st.columns([1.15, 1.0])
        with exp_left:
            st.markdown(expl["day_summary"])
            st.markdown("**Key Drivers (Quantified):**")
            for bullet in expl["driver_bullets"]:
                st.markdown(f"- {bullet}")

            if model_choice == "best" and expl["concept_deltas"]:
                active_concepts = [(c, v) for c, v in expl["concept_deltas"].items() if abs(v) >= 0.5]
                concepts = [c for c, _ in active_concepts]
                vals = [v for _, v in active_concepts]
                colors = ["#0D9488" if v >= 0 else "#E11D48" for v in vals]
                bar_fig = go.Figure(
                    go.Bar(
                        x=vals,
                        y=concepts,
                        orientation="h",
                        marker_color=colors,
                        text=[f"{'+' if v >= 0 else ''}{round(v):,}" for v in vals],
                        textposition="outside",
                    )
                )
                bar_fig.update_layout(
                    height=260,
                    margin=dict(l=10, r=40, t=35, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    title="Day-Level Drivers vs. Typical Comparable Day (Rentals)",
                    xaxis=dict(title="Impact on Daily Rentals", gridcolor="rgba(148, 163, 184, 0.25)"),
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(bar_fig, use_container_width=True)

        with exp_right:
            st.markdown("**Why the Top 3 Peak Hours Are High (or Shifted):**")
            for p in expl["peak_hours"]:
                st.markdown(
                    f"""
                    <div class="peak-card">
                        <strong>#{p['rank']} — {p['hour_label']} ({p['expected_rentals']:,} expected rentals)</strong><br/>
                        {p['full_text']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab2:
        st.header("Verify Explanations: Live What-If & Faithfulness Check")
        st.write(
            "Test whether the active model actually responds in the direction and magnitude claimed by the explanation. "
            "Notice that switching the sidebar to the **Baseline** produces a **0-bike change**, proving its explanation is faithful."
        )

        ctrl_col, res_col = st.columns([1, 2])
        with ctrl_col:
            temp_shift = st.slider("Shift Forecast Temperature (deg C)", -10, 10, 6, step=1)
            wx_choice = st.selectbox(
                "Override Forecast Weather Condition",
                ["Keep Scheduled Forecast", "Clear", "Cloudy / Misty", "Light Rain / Snow"],
            )
            hol_choice = st.selectbox(
                "Override Holiday Calendar",
                ["Keep Scheduled Calendar", "Force Public Holiday", "Force Normal Day"],
            )

        wx_map = {
            "Keep Scheduled Forecast": None,
            "Clear": 1,
            "Cloudy / Misty": 2,
            "Light Rain / Snow": 3,
        }
        hol_map = {
            "Keep Scheduled Calendar": None,
            "Force Public Holiday": True,
            "Force Normal Day": False,
        }

        day_tree_model = load_day_model(date_str, selected_key) if model_choice == "best" else None
        cf = run_live_counterfactual(
            feat_df,
            date_str,
            model_choice=model_choice,
            temp_delta_c=float(temp_shift),
            weather_override=wx_map[wx_choice],
            holiday_override=hol_map[hol_choice],
            tree_model=day_tree_model,
            baseline_model=SeasonalNaiveForecaster(),
        )

        with res_col:
            m_a, m_b, m_c = st.columns(3)
            m_a.metric("Original Forecast Total", f"{round(cf['orig_total']):,} bikes")
            m_b.metric("Modified What-If Total", f"{round(cf['mod_total']):,} bikes")
            d_tot = round(cf["delta_total"])
            m_c.metric("Actual Model Change", f"{'+' if d_tot >= 0 else ''}{d_tot:,} bikes")

            cf_fig = go.Figure()
            cf_fig.add_trace(
                go.Scatter(
                    x=cf["hours"],
                    y=cf["orig_pred"],
                    mode="lines+markers",
                    name="Original Forecast",
                    line=dict(color="#2563EB", width=3),
                )
            )
            cf_fig.add_trace(
                go.Scatter(
                    x=cf["hours"],
                    y=cf["mod_pred"],
                    mode="lines+markers",
                    name="What-If Modified Forecast",
                    line=dict(color="#0D9488", width=3, dash="dash"),
                )
            )
            cf_fig.update_layout(
                height=320,
                margin=dict(l=20, r=20, t=35, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(
                    title="Hour of Day",
                    tickmode="array",
                    tickvals=list(range(0, 24, 3)),
                    ticktext=[format_hour_12h(h) for h in range(0, 24, 3)],
                    gridcolor="rgba(148, 163, 184, 0.25)",
                ),
                yaxis=dict(title="Predicted Rentals / Hour", gridcolor="rgba(148, 163, 184, 0.25)"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(cf_fig, use_container_width=True)

        if model_choice == "baseline":
            st.info(
                "Active model is **Seasonal Naive (Baseline)**: modifying tomorrow's temperature, weather, or holiday status "
                f"moved the forecast by **{d_tot} bikes**, directly confirming the explanation that the baseline ignores tomorrow's weather and calendar."
            )
        else:
            wx_attr = round(expl["concept_deltas"].get("Weather Forecast", 0.0))
            st.success(
                f"On {date_str}, TreeSHAP attributed **{'+' if wx_attr >= 0 else ''}{wx_attr:,} rentals** to Weather Forecast vs. a typical day. "
                f"Under your live What-If scenario, the actual {selected_name} model shifted by **{'+' if d_tot >= 0 else ''}{d_tot:,} rentals**."
            )

        st.markdown("---")
        st.subheader("28-Day Automated Explanation Faithfulness Audit")
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Directional Sign Match", f"{faith_meta['overall_directional_consistency_pct']:.1f}%")
        f2.metric("Magnitude Correlation (r)", f"{faith_meta['overall_pearson_r']:.3f}")
        f3.metric("Max Additivity Error", f"{faith_meta['max_raw_additivity_error']:.2e}")
        f4.metric("Raw Feature Name Leaks", f"{faith_meta['raw_feature_name_violations']}")

    with tab3:
        st.header("Model Comparison, Tuning Evidence & Leakage Controls")
        comp_df = pd.DataFrame(comp_meta["models"]).rename(
            columns={
                "model_name": "Model",
                "test_mae": "Test MAE (bikes/hr)",
                "test_rmse": "Test RMSE (bikes/hr)",
                "runtime_sec": "28-Day CPU Runtime (s)",
                "is_selected": "Selected for Tool",
            }
        )
        st.dataframe(
            comp_df[["Model", "Test MAE (bikes/hr)", "Test RMSE (bikes/hr)", "28-Day CPU Runtime (s)", "Selected for Tool"]],
            hide_index=True,
            use_container_width=True,
        )

        cmp_fig = go.Figure()
        cmp_fig.add_trace(
            go.Bar(name="Test MAE", x=comp_df["Model"], y=comp_df["Test MAE (bikes/hr)"], marker_color="#0D9488")
        )
        cmp_fig.add_trace(
            go.Bar(name="Test RMSE", x=comp_df["Model"], y=comp_df["Test RMSE (bikes/hr)"], marker_color="#2563EB")
        )
        cmp_fig.update_layout(
            barmode="group",
            height=340,
            margin=dict(l=20, r=20, t=35, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(gridcolor="rgba(148, 163, 184, 0.25)"),
        )
        st.plotly_chart(cmp_fig, use_container_width=True)

        st.info(
            f"**Selection Justification ({selected_name}):** Chosen for the planning tool because it achieves the lowest "
            "28-day rolling error, trains and updates across all 28 days well within the 10-minute CPU budget, and provides "
            "exact, additive TreeSHAP attributions in bike-rental units with <10 ms interactive What-If inference."
        )

        st.subheader("Pre-Test Tuning Results (Strictly Nov 6 - Dec 3, 2012)")
        tune_df = pd.DataFrame(tuning_meta["experiments"]).rename(
            columns={
                "setting": "Tuned Setting",
                "candidate": "Candidate",
                "val_mae": "Validation MAE",
                "val_rmse": "Validation RMSE",
                "runtime_sec": "CPU Time (s)",
            }
        )
        st.dataframe(
            tune_df[["Tuned Setting", "Candidate", "Validation MAE", "Validation RMSE", "CPU Time (s)"]],
            hide_index=True,
            use_container_width=True,
        )

        st.subheader("Weather Regime Ablation & Leakage Audit (Test Period)")
        abl_df = pd.DataFrame(comp_meta["weather_ablation"]).rename(
            columns={
                "regime": "Weather Regime",
                "mae": "Test MAE",
                "rmse": "Test RMSE",
                "runtime_sec": "CPU Time (s)",
                "note": "Operational Meaning",
            }
        )
        st.dataframe(
            abl_df[["Weather Regime", "Test MAE", "Test RMSE", "CPU Time (s)", "Operational Meaning"]],
            hide_index=True,
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
