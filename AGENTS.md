# AGENTS.md — Sea-Tac Tomorrow (BUS AN 517 · Team 20)

This repository holds Team 20's BUS AN 517 final capstone project: **Sea-Tac Tomorrow — Forecasting Next-Day Flight Disruptions**.
Read `PRODUCT.md`, `COURSE_RUBRIC.md`, and `PLAN.md` before proposing features or editing code.

## Project Identity & Deadlines
- **Team 20**: Prince Ovbiebo, Alex Sun, Emily Han, Szu Yu, Lin, July Chen
- **Track**: Track A — Predictive model in a product (wrapped in a local Streamlit app)
- **Hard Submission (Deck + Model Card + Product/Repo Link)**: Fri, Dec 4, 2026
- **Demo Day**: Sat, Dec 5, 2026 (5:00 live pitch + demo, 2:00 judge Q&A)

## Technical Scope Guardrails (Stay Strictly Inside BUS AN 517)
Only use methods and vocabulary the team covered in Weeks 1–6 and can confidently defend in judge Q&A:
- **Allowed models**: 4-week rolling baseline, `LinearRegression` / `Ridge` / `Lasso` (Week 2), `LogisticRegression` / `DecisionTreeClassifier` (Week 3), `RandomForest` / `XGBoost` (Week 4).
- **Allowed explainability**: Local **SHAP waterfall** translated into a 1-sentence executive explanation naming top 2–3 features *with their actual values and direction* + **Global SHAP** audit (Week 4).
- **Allowed uncertainty / risk tools**: Residual plot & outlier inspection (Week 2), bootstrap standard error / ±1 MAE band (Week 1), Precision/Recall vs. Threshold dial + asymmetric dollar cost matrix (Week 3), Population Stability Index / drift check (Week 1), and Human-in-the-Loop "Confirm First" guardrail (Week 6).
- **Explicitly OUT OF SCOPE (do not add unless asked)**: Quantile Regression, LightGBM, PyTorch/deep learning, live Ollama LLM calls (per Week 6 "Use the Least Autonomy That Works" — use deterministic SHAP-to-English templates instead), cloud databases, Docker, or re-downloading BTS zips.

## Non-Negotiable ML Hygiene Rules
1. **Strict temporal split, zero peeking**: Train on `2023–2024`, tune models & alert thresholds on `2025` validation (or temporal CV inside `2023–2025`), evaluate **once** on held-out `2026` (`2026-01-01` to `2026-08-31`).
2. **Zero leakage**: Every rolling/lagged flight feature uses `.shift(1)`. Only evening-before inputs enter the model. Document any observed-vs-forecast weather gap transparently.
3. **"Compared to what?"**: Never report a metric in isolation. Every RMSE, MAE, PR-AUC, Recall, and Dollar Cost must sit directly next to the 4-week rolling baseline (and base rate for classification).
4. **Never celebrate accuracy on imbalanced classes**: For High-Alert classification, lead with **PR-AUC vs. base rate**, **Recall**, **Precision**, and **Expected Dollar Cost** (`[[TN, FP], [FN, TP]]` — double-check FP vs. FN indices!).
5. **No secrets or paid APIs**: Use free, keyless sources only (`sea_departures.csv` + Open-Meteo API).

## Decision Line (Inspired by *Building Lovd with Claude*)
- **AI decides alone**: Code structure, helper functions, bug fixes, Streamlit layout polish, chart styling, unit/sanity checks, deterministic text formatting.
- **Ask the team first**: Adding any new external library or API, changing the staffing alert thresholds or dollar cost assumptions, changing the slide/demo story, or deleting existing files (`sea_departures.csv`, `sea_flights.py`).

## Runtime & Environment
- Default system `python3` is `3.15.0` (missing ML wheels). Always use `uv` with Python 3.12:
  ```bash
  uv venv --python 3.12 .venv
  source .venv/bin/activate
  uv pip install pandas numpy scikit-learn xgboost shap streamlit plotly matplotlib requests holidays joblib
  ```
- Export flat CSV artifacts (`artifacts/predictions_2026.csv`, `artifacts/metrics_summary.csv`, `artifacts/worst_15_misses_2026.csv`) so non-coding teammates can work independently in Google Sheets, Docs, and Slides.
- Log every meaningful design or scope decision with the date in `PLAN.md`.
