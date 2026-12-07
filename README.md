# 🚲 Bike-Share Demand Planner with Explainable Forecasts

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LightGBM](https://img.shields.io/badge/Selected%20Model-Tuned%20LightGBM-0D9488)
![Test MAE](https://img.shields.io/badge/28--Day%20Test%20MAE-35.85%20(--43.0%25)-16A34A)
![CPU Runtime](https://img.shields.io/badge/Full%20CPU%20Pipeline-4m%2012s-2563EB)
![Leakage](https://img.shields.io/badge/Future%20Leakage-Zero%20(11%20PM%20Cutoff)-0F172A)
[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://bike-share-demand-planner-rap.streamlit.app/)
[![Demo Video](https://img.shields.io/badge/Demo%20Video-Watch%20on%20YouTube-FF0000?logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=Maw_kmqxNQo)

An end-to-end, leakage-proof **24-hour-ahead hourly demand forecasting and plain-language explainability console** built on the official UCI Bike Sharing dataset (Capital Bikeshare, Washington, D.C., 2011–2012). Designed for city bike-share operations staff who need to stage bikes at residential hubs and clear downtown docks **before** demand peaks — backed by exact TreeSHAP attributions, live counterfactual faithfulness verification, and a 6-model multi-paradigm CPU benchmark.

- **🌐 Live Deployed App:** [https://bike-share-demand-planner-rap.streamlit.app/](https://bike-share-demand-planner-rap.streamlit.app/)
- **🎥 Demo Video (4 min 40 sec, 1080p):** [Watch on YouTube](https://www.youtube.com/watch?v=Maw_kmqxNQo)
- **📄 Explainability Methodology & Validation Brief (1-Page PDF):** [docs/Bike_Share_Demand_Planner_Brief.pdf](docs/Bike_Share_Demand_Planner_Brief.pdf) *(Markdown: [docs/explanation_method.md](docs/explanation_method.md))*

---

## 📸 Application Preview

### 1. Daily Demand Planner — 24h Forecast, Uncertainty Band & Rebalancing Advice
![Daily Demand Planner](docs/images/01_daily_planner.png)

### 2. Plain-Language Forecast Explanation & Peak-Hour Cards (Zero Raw Feature Names)
![Plain-Language Explanation Panel](docs/images/04_explanation_panel.png)

### 3. Live Counterfactual Verification (What-If) & 28-Day Faithfulness Audit
![Live What-If Verification](docs/images/02_whatif_verification.png)

### 4. Multi-Paradigm Model Comparison, Pre-Test Tuning & Weather Leakage Ablation
![Model Comparison and Tuning](docs/images/03_model_comparison.png)

---

## 🏗️ End-to-End System Architecture

```mermaid
flowchart LR
    A["UCI hour.csv<br/>(17,379 Observed Hours)"] --> B["Causal Grid Builder<br/>17,544 Complete Hours<br/>165 Missing Filled Causally"]
    B --> C["Leakage-Proof Feature Engine<br/>Drop casual/registered/atemp<br/>Static D.C. Holidays<br/>NOAA 24h Weather Proxy"]
    C --> D["Pre-Test Validation & Tuning<br/>Strictly Nov 6 - Dec 3, 2012<br/>(Model & Feature Lock-In)"]
    D --> E["True Daily Rolling Test<br/>Dec 4 - Dec 31, 2012<br/>6 Models · D-1 23:00 Cutoff"]
    E --> F["Exact Raw-Unit TreeSHAP<br/>5 Operator Concepts<br/>Contrastive vs. 4-Wk Baseline"]
    F --> G["Counterfactual Faithfulness Audit<br/>81.5% Sign Match · r = 0.940<br/>0 Raw Feature Name Leaks"]
    E --> H["Streamlit Operations Console<br/>3 Tabs · Live What-If (&lt;10 ms)"]
    F --> H
    G --> H
```

---

## 🛡️ Strict 11:00 PM Operational Cutoff (Zero-Leakage Guarantee)

Every forecast for target day $D$ (`00:00–23:00`) is generated at **`D-1 23:00` (11:00 PM the night before)**. All splits, feature pipelines, and unit tests enforce this temporal barrier:

```mermaid
flowchart TD
    subgraph ALLOWED["ALLOWED AT 11:00 PM CUTOFF (t ≤ D-1 23:00)"]
        A1["Historical Hourly Demand (≤ 11 PM)"]
        A2["Static Washington, D.C. Holiday Calendar"]
        A3["NOAA-Calibrated 24h Weather Forecast Proxy"]
        A4["Causal Forward-Fill for 165 Missing Weather Hours"]
    end

    WALL["STRICT 11:00 PM OPERATIONAL CUTOFF WALL"]

    subgraph BLOCKED["STRICTLY BLOCKED / DROPPED"]
        B1["Post-Event Columns (casual, registered, instant, atemp)"]
        B2["Observed Actual Weather for Day D"]
        B3["Future-Peeking Holiday Shifts (.shift(-24))"]
        B4["Any Hyperparameter Tuning or Selection After Dec 3"]
    end

    ALLOWED --> WALL
    WALL -. "Enforced by tests/test_no_leakage.py" .-x BLOCKED
```

---

## 📂 Complete Project Structure

```text
bike-share-demand-planner/
├── app/
│   └── streamlit_app.py              # 3-tab Streamlit operations console + live What-If engine
├── .streamlit/
│   └── config.toml                   # High-contrast light theme configuration
├── src/
│   ├── config.py                     # Split dates, seeds, 11 PM cutoff, 5 operator concepts, unit converters
│   ├── data_loader.py                # UCI download, 17,544h grid, causal weather ffill, D.C. holidays, weather proxy
│   ├── features.py                   # Strictly causal feature builder (3 weather regimes, 3 lag modes)
│   ├── evaluation.py                 # True daily expanding rolling evaluator (refit_every_n_days=1 on test)
│   ├── tuning.py                     # Strictly pre-test (Nov 6–Dec 3) history, lag, and complexity sweeps
│   ├── explainability.py             # Raw-unit contrastive TreeSHAP, baseline narratives, confidence, rebalancing advice
│   ├── faithfulness.py               # Automated 28-day weather perturbation audit + additivity & leak checks
│   ├── run_pipeline.py               # End-to-end orchestrator (generates all artifacts in ~4m 12s on CPU)
│   └── models/
│       ├── base.py                   # Unified Forecaster interface
│       ├── baseline.py               # Seasonal Naive (t - 168h) baseline
│       ├── lgbm_model.py             # Selected Tuned LightGBM + exact TreeSHAP + joblib save/load
│       ├── gbdt_alt_model.py         # CatBoost (symmetric trees) & XGBoost benchmarks
│       ├── classical_ts_model.py     # Prophet additive time-series benchmark
│       ├── dl_seq2seq_model.py       # PyTorch Seq2Seq GRU with future-covariate decoder
│       └── chronos_model.py          # Amazon Chronos-Bolt-Tiny (9M) pretrained foundation model
├── tests/
│   ├── test_no_leakage.py            # Verifies 17,544h grid, 0 forbidden cols, lag causality, static holidays
│   └── test_explanations.py          # Verifies TreeSHAP additivity, 0 raw feature names, model-switch fidelity
├── artifacts/                        # Pre-computed forecasts, SHAP attributions, audit JSONs & 28 daily models
│   ├── daily_models/                 # 28 serialized LightGBM daily models (2012-12-04.joblib .. 2012-12-31.joblib)
│   ├── test_predictions.parquet      # 672 hourly rows across test window (all models + 80% uncertainty bands)
│   ├── shap_attributions.parquet     # Exact raw-unit hourly TreeSHAP values
│   ├── explanations_best.json        # Operator-ready plain-language explanations (Tuned LightGBM)
│   ├── explanations_baseline.json    # Model-faithful baseline explanations (Seasonal Naive)
│   ├── model_comparison.json         # 6-model benchmark + 3-regime weather ablation metrics
│   ├── tuning_results.json           # Pre-test validation sweep results (Nov 6 – Dec 3)
│   └── faithfulness_report.json      # 28-day counterfactual faithfulness audit summary
├── data/
│   ├── raw/hour.csv                  # Official UCI Bike Sharing hourly dataset
│   └── processed/hourly_grid.parquet # Complete 17,544-hour causal grid
├── docs/
│   ├── Bike_Share_Demand_Planner_Brief.pdf  # 1-page executive write-up PDF (method, validation & limitations)
│   ├── explanation_method.md                # Markdown source of the technical write-up
│   └── images/                              # Application screenshots embedded in this README
├── demo_video.mp4                    # Local copy of the 4m 40s 1080p demo video (also on YouTube)
├── pyproject.toml                    # Pytest configuration
├── requirements.txt                  # Pinned open-source Python dependencies
└── README.md                         # Project documentation (this file)
```

---

## 🚀 Step-by-Step Setup & How to Run (Top to Bottom)

### Prerequisites
- **Python 3.10+** (tested on Python 3.13)
- **CPU-only machine** (no GPU required; full pipeline finishes in **4 min 12 sec** on CPU)
- Internet access only on the very first run if re-downloading `hour.csv` or `chronos-bolt-tiny` (both data and pre-computed artifacts are already included for instant launch)

### Step 1: Clone the Repository & Create a Virtual Environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/RISHIVELS/Bike-share-demand-planner.git
cd bike-share-demand-planner
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
git clone https://github.com/RISHIVELS/Bike-share-demand-planner.git
cd bike-share-demand-planner
python3 -m venv .venv
source .venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Launch the Interactive Web App Immediately (Using Included Artifacts)
```bash
streamlit run app/streamlit_app.py
```
Open **`http://localhost:8501`** in your browser. All 28 test-day models, forecasts, explanations, and audit reports are pre-generated in `artifacts/` so the UI loads in seconds.

### Step 4 (Optional): Re-Run the Entire ML Pipeline from Scratch on CPU
To regenerate every dataset, tuning sweep, 6-model daily rolling test, TreeSHAP explanation, and faithfulness audit from raw data:
```bash
python -m src.run_pipeline
```
- **Verified CPU Runtime:** `251.97 seconds` (**4 min 12 sec** — well under the 10-minute CPU limit).

### Step 5: Run Automated Leakage & Explainability Tests
```bash
pytest -v
```
Expected output: **`4 passed`** covering complete hourly grid integrity, zero forbidden post-event columns, strict lag/holiday causality, exact TreeSHAP additivity, and zero raw feature-name leaks across all 28 days × both UI models.

---

## 🧭 Navigating the Operations Web App

1. **Sidebar Controls (`Demand Planner`):**
   - **Quick Demo Dates:** Jump straight to `Normal (Dec 14)`, `Holiday (Dec 25)`, or `Storm + Post-Holiday (Dec 26)`, or pick any date in `2012-12-04` – `2012-12-31`.
   - **Active Model:** Toggle between **`Tuned LightGBM (Best)`** and **`Seasonal Naive (Last Week Baseline)`** — charts, 28-day MAE/RMSE, and plain-language explanations all update faithfully to reflect the active model.
2. **Tab 1 — `Daily Demand Planner`:**
   - Displays the `High / Moderate / Low Confidence` badge, KPI strip (`Predicted`, `Actual`, `Typical Comparable Day`, `vs. Typical`), 24-hour chart with **80% conformal uncertainty band**, **Top 3 Peak Hours**, **Operator Rebalancing Action**, and **Plain-Language Forecast Explanation** (with horizontal driver chart and two-part peak-hour cards).
3. **Tab 2 — `Verify Explanations (What-If)`:**
   - Shift forecast temperature (`-10°C` to `+10°C`), override weather (`Clear`, `Cloudy / Misty`, `Light Rain / Snow`), or override holiday status to verify the live model moves in the exact direction and scale claimed by TreeSHAP.
   - **Faithfulness Check:** Switch the sidebar to **Seasonal Naive** on Tab 2 and observe **`+0 bikes` change**, directly proving the baseline ignores tomorrow's weather.
4. **Tab 3 — `Model Comparison & Tuning`:**
   - Full 6-model benchmark table & chart, pre-test November tuning results (`No Lags` vs. `Extended Lags`), and the 3-regime weather leakage ablation table.

---

## 📊 Key Results & Engineering Findings

### 1. Multi-Paradigm Model Benchmark (True Daily Rolling, Dec 4–31, 2012)
Evaluated across all `670` observed test hours with strict `D-1 23:00` cutoffs:

| Model | Paradigm | Test MAE (bikes/hr) | Test RMSE (bikes/hr) | 28-Day CPU Time | Role |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Tuned LightGBM** | Leaf-wise GBDT | **35.85** | **57.76** | **14.05 s** | **Selected Model** |
| CatBoost (Symmetric Trees) | Oblivious GBDT | 34.58 | 56.45 | 61.04 s | Benchmark |
| Chronos-Bolt-Tiny (9M) | Pretrained DL Foundation | 39.08 | 62.01 | 0.80 s | Benchmark |
| PyTorch Seq2Seq GRU | Trained Deep Learning | 40.81 | 61.64 | 51.04 s | Benchmark |
| Seasonal Naive (Last Week) | Baseline (`t - 168h`) | 62.88 | 110.18 | 0.15 s | UI Baseline |
| Prophet (Additive TS) | Classical Additive TS | 76.91 | 116.18 | 31.58 s | Benchmark |

- **Why Tuned LightGBM was selected:** Locked strictly on pre-test validation (`Nov 6 – Dec 3`), where LightGBM outperformed CatBoost (`44.56` vs. `49.28` Val MAE), runs **4× faster on CPU** (`14.05 s` vs. `61.04 s`), cuts Test MAE by **43.0%** vs. Seasonal Naive, and provides millisecond exact TreeSHAP attributions.

### 2. Pre-Test Tuning Insight — Why Dropping Lags Won
On the pre-test validation window (`Nov 6 – Dec 3, 2012`), **removing lag features (`No Lags`: `46.22` Val MAE)** outperformed **`Extended Lags + Rolling` (`50.92` Val MAE)** by **9.2%**, because extreme disruptions from **Hurricane Sandy (Oct 29–30)** and **Thanksgiving (Nov 22)** corrupted recent `24h` and `168h` demand lags.

### 3. 3-Regime Weather Ablation (Test Set, Tuned LightGBM)
Because tomorrow's exact weather is never known at 11:00 PM, we benchmark all three weather regimes:

| Weather Regime | Test MAE | Test RMSE | Operational Meaning |
| :--- | :---: | :---: | :--- |
| **Regime A:** Yesterday's Weather Persistence | `42.87` | `69.99` | Zero future weather info (lower bound) |
| **Regime B:** NOAA-Calibrated 24h Forecast (**Default**) | **`35.85`** | **`57.76`** | Realistic operational forecast accuracy |
| **Regime C:** Oracle Observed Weather | `32.70` | `53.02` | Non-operational theoretical upper bound |

### 4. Automated Explanation Faithfulness Audit (28-Day Test Set)
- **Max Raw TreeSHAP Additivity Error:** `1.59e-12` (exact bike-rental reconciliation)
- **Weather Perturbation Directional Sign Match:** `81.5%`
- **Weather Perturbation Magnitude Correlation:** `r = 0.940`
- **Raw Feature-Name Leaks in Operator Prose:** `0` across all 28 days × both models

For full mathematical details, calibration methodology, and limitations, see [docs/explanation_method.md](docs/explanation_method.md).
