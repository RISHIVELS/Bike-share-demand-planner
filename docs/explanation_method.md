# Explanation Methodology, Validation, and Limitations

**Live App:** [https://bike-share-demand-planner-rap.streamlit.app/](https://bike-share-demand-planner-rap.streamlit.app/) · **GitHub:** [Bike-share-demand-planner](https://github.com/RISHIVELS/Bike-share-demand-planner) · **Demo Video (4:40):** [YouTube](https://www.youtube.com/watch?v=Maw_kmqxNQo)

## 1. Model-Faithful Explanation Method

Operations staff do not trust black-box hourly numbers, nor do they understand internal feature names such as `hum` or `cnt_lag_168`. Our explanation engine derives every statement directly from the active model's mechanics and translates those signals into plain English with physical units (°C, % humidity, km/h wind speed).

### Tuned LightGBM (Contrastive TreeSHAP in Rental Units)
Because LightGBM is trained directly on raw hourly rental counts (`cnt`) with an L2 objective, `shap.TreeExplainer` decomposes each hourly prediction $\hat{y}^{\text{raw}}_{D,h}$ into exact, additive bike-rental contributions:
$$\hat{y}^{\text{raw}}_{D,h} = \phi_0 + \sum_{j=1}^{p} \phi_{D,h,j}$$

To answer the operator's practical question (*"Why is tomorrow higher or lower than normal?"*), we construct a strictly causal **Comparable Reference Set** from history prior to day $D$: the last four non-holiday days matching day $D$'s day of week (e.g., the prior four normal Fridays). Evaluating the same day-$D$ LightGBM booster on those four comparable days yields the typical hourly baseline $\bar{y}_{\text{comp}, h}$ and reference SHAP vector $\bar{\phi}_{\text{comp}, h, j}$. Grouping features into clean operator concepts (**Weather Forecast**, **Schedule & Calendar**, **Time of Year**, **Overall Ridership Level**) lets day-level and hour-level differences decompose additively in bike-rental units. Because operational forecasts are clipped at zero overnight, we also compute and display the exact `clipping_floor_adj_delta` whenever non-negativity clipping shifts daily totals by $\ge 5$ rentals.

For each of the **Top 3 Peak Hours**, we use a **two-part anchored explanation**: (1) the *peak driver*, citing the model's global schedule/commute lift at that hour vs. an average hour, and (2) *tomorrow's delta*, decomposing how tomorrow differs from a typical comparable day at that exact hour.

### Seasonal Naive Baseline (Faithful Switch)
When the user switches the model selector to **Seasonal Naive**, the entire explanation layer switches to mirror `lag_168`: it names the exact date 7 days earlier whose counts are being copied, states the historical difference vs. the 4-week comparable mean, and explicitly warns that tomorrow's weather forecast and holiday schedule are ignored.

### Honest Forecast-Time Uncertainty
Confidence (`High`, `Moderate`, or `Low`) is scored strictly from information available at `D-1 23:00`: public holidays (`holidays.US(subdiv="DC")`), holiday eves (Dec 24, Dec 31), post-holiday carryovers (Dec 26), severe forecasted weather (`>= 4` hours of rain/snow or extreme temperature/wind percentiles), out-of-distribution weather vectors, and elevated past-7-day rolling MAE. Chart uncertainty bands show empirical 80% intervals computed from strictly past 60-day hourly residuals.

---

## 2. Quantitative Validation Results

We audited every explanation across all 28 test days (670 observed test hours, Dec 4–31, 2012) in `src/faithfulness.py` and `tests/test_explanations.py`:

- **Exact Raw TreeSHAP Additivity:** Maximum discrepancy $|\hat{y}^{\text{raw}} - (\phi_0 + \sum \phi_j)|$ across all 672 test hours was **$1.59 \times 10^{-12}$** bikes; clipped daily totals reconciled within **$0.004$** bikes.
- **Comparable-Baseline Counterfactual Perturbation:** Replacing tomorrow's `Weather Forecast` features with the 4-week comparable-day average and re-running each day's serialized LightGBM booster produced **81.5% directional sign agreement** on active weather days (`|attribution| >= 15` bikes) and a Pearson magnitude correlation of **$r = 0.940$** between TreeSHAP weather attributions and actual model prediction shifts.
- **Plain-Language Leakage Audit:** Automated regex scanning across all 28 test days and both selectable models confirmed **0 occurrences** of raw column names in operator-facing text.
- **Dual-Model Interactive Proof:** In the app's *Verify Explanations* tab, shifting temperature by $+10^\circ\text{C}$ moves LightGBM upward as claimed while moving Seasonal Naive by exactly **$0$ bikes**.

---

## 3. Known Limitations

1. **Correlated Seasonal and Temperature Effects:** Cold late-December temperatures and winter calendar coordinates (`sin_doy`, `days_since_start`) are naturally correlated, so TreeSHAP splits credit across `Weather Forecast` and `Time of Year` rather than isolating temperature in isolation.
2. **Weather Forecast Error vs. Model Error:** Explanations faithfully describe how the model reacts to the *forecasted* weather available at `D-1 23:00` (MAE `35.85` under NOAA-calibrated forecast noise vs. `32.70` under oracle weather). If a sudden storm arrives unforecasted, the explanation cannot anticipate it.
3. **One-Sample Annual Holiday Regimes:** With only two years of training data, events like Christmas Day (Dec 25) and the Christmas–New Year vacation bridge (Dec 26–31) have at most one prior observation, making low-confidence flagging essential.
