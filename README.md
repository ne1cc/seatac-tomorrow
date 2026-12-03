# Sea-Tac Tomorrow — Forecasting Next-Day Flight Disruptions

**BUS AN 517 · ML/AI Methods & Applications · Team 20**
*Prince Ovbiebo, Alex Sun, Emily Han, Szu Yu, Lin, July Chen*

**Live Interactive App:** https://seatac-tomorrow-hvxvxzt8aidltcu3dpkzfw.streamlit.app/

Every evening at **6:00 PM**, **Sea-Tac Tomorrow** forecasts how many Seattle-Tacoma International Airport (`SEA`) departures will leave **15+ minutes late or be cancelled** the next day and turns that forecast into a cost-calibrated **LOW / NORMAL / HIGH** staffing alert backed by a plain-English driver brief and a **Confirm First** human-in-the-loop guardrail.

---

## Held-Out 2026 Results (*"Compared to What?"*)

Trained strictly on `2023–2024` (`703` days), tuned strictly on `2025` validation (`365` days), and evaluated **once** on held-out `Jan–Aug 2026` (`243` unseen days) with no future data in features (`.shift(1)` lags). Observed Open-Meteo weather and full-day prior-day counts stand in for what is known at 6 PM, so live 6 PM accuracy will likely be lower than this backtest:

| Track | Model | Held-Out 2026 Performance | vs. 4-Week Rolling Baseline |
|---|---|---|---|
| **Disrupted Count** | **Ridge (Selected)** | **MAE `21.02`**, RMSE `31.65`, R² `0.62` | **−36% MAE** vs. `32.82` baseline (beats RF `21.25` & XGBoost `21.51`) |
| **High Alert (`≥150`)** | **Logistic Regression (Selected, cutoff `0.72`)** | **PR-AUC `0.674`** (3.6× base rate `0.185`), **Recall `62.2%`**, Flag Rate `21.0%` | Beats 2025-tuned 127-flight rule on false alarms (`23 vs. 45`) & misses (`17 vs. 20`); **`~$125k/yr` net staffing savings** (all standby calls paid at `$2.5k`, `$12k FN`) |
| **Leakage Stress Test** | 24-Hr Forecast Noise (100 runs) | **MAE `21.13`** (±0.17), PR-AUC `0.657` | Only `+0.11` flight shift; **84.5%** of signal is schedule + `.shift(1)` carryover |

---

## Run Locally (1 Command)

```bash
./run_demo.sh
```

Or manually with `uv` (Python 3.12 recommended):
```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
streamlit run app.py
```

The Streamlit app reads precomputed artifacts under `artifacts/` and runs **100% offline** in `<1 second`.

### Verify Anti-Leakage Checks (Automated Audit & Tests)

```bash
.venv/bin/python -m src.leakage_audit
.venv/bin/python -m unittest discover -s tests -v
```

Verifies perturbation lag isolation (`.shift(1)`), zero post-hoc target columns, strict chronological splits, 100-run 24-hour weather forecast-noise stress testing (`MAE 21.02 → 21.13`), zero-weather ablation (`MAE 21.61`), and 6:00 PM intraday `lag_1` cutoff + combined proxy stress testing (`MAE 22.74`, `PR-AUC 0.586`). See [`docs/LEAKAGE_REPORT.md`](docs/LEAKAGE_REPORT.md) for the complete technical audit.

---

## Project Structure

```text
├── app.py                            # 1-page local Streamlit ops briefing app
├── src/
│   ├── data.py                       # BTS flight aggregation + Open-Meteo weather cache + .shift(1) features
│   ├── train.py                      # Temporal train/val/2026-test pipeline, cost cutoff tuning & SHAP
│   ├── brief.py                      # Deterministic SHAP-to-English 1-sentence brief & HITL guardrails
│   ├── live.py                       # Real-time Ridge/LogReg inference, live Open-Meteo fetch & linear SHAP
│   └── leakage_audit.py              # Reproducible 5-check anti-leakage engine & Monte Carlo stress tests
├── tests/test_leakage.py             # 5 automated anti-leakage unit tests
├── docs/LEAKAGE_REPORT.md            # Graduate-level Data Leakage Technical Audit & Vulnerability Report
├── artifacts/                        # Frozen trained models, 2026 predictions, scorecard, SHAP & audit CSVs
├── data/sea_weather_daily.csv        # Cached Open-Meteo daily SEA weather (2023–2026)
├── sea_tac_tomorrow_analysis.ipynb   # Readable W1–W4 style walkthrough notebook
├── MODEL_CARD.md                     # 1-page Responsible Deployment Model Card
└── requirements.txt                  # Python 3.12 dependencies (Streamlit Community Cloud ready)
```

*(Raw `sea_departures.csv` — 603,080 BTS departures from Jan 2023 to Aug 2026 — can be re-downloaded free from the US Bureau of Transportation Statistics via `sea_flights.py --download`.)*
