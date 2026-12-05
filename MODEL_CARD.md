# Model Card & Deployment Blueprint — Sea-Tac Tomorrow

> **Starter Draft for Role 3 (Responsible Deployment & Model Card Lead):**
> All model metrics, splits, drift scores, and top 2026 misses below are real, verified outputs from `artifacts/metrics_summary.csv` and `artifacts/worst_15_misses_2026.csv`. Role 3's job is to add real-world context on the top 2–3 2026 failure dates (e.g., `2026-03-13` and `2026-07-16`) and export this as a crisp 1-page PDF for **Friday, Dec 4**.

---

## 1. Model Overview & Intended Use
- **System Name:** Sea-Tac Tomorrow — 6:00 PM Evening Operations Briefing (BUS AN 517 · Team 20)
- **Primary User:** SEA airline station manager (e.g., Alaska / Delta) or Port of Seattle evening duty operations manager.
- **Intended Use:** Decision-support recommendation at **6:00 PM** forecasting next-day SEA disrupted departures (delayed 15+ minutes or cancelled) and assigning a **LOW / NORMAL / HIGH** staffing alert tier for tomorrow's shift roster.
- **Out-of-Scope / Prohibited Uses:** Never use for flight safety/ATC dispatch, automated passenger rebooking, or automatic shift scheduling without human sign-off.
- **Models Selected (Strictly on 2025 Validation — Zero Peeking at 2026):**
  - **Disrupted Count Regressor:** Regularized Linear Regression (**Ridge** — beat Random Forest and XGBoost on both 2025 validation and 2026 held-out test, and provides exact additive feature explanations).
  - **High-Alert Classifier (`≥150` disrupted/day):** Class-Weighted **Logistic Regression** (highest PR-AUC on both 2025 val and 2026 test; tuned to `0.72` cutoff on 2025 val respecting a `≤20%` standby crew capacity cap).
  - **Briefing Layer:** Deterministic 1-sentence plain-English template grounded directly in local feature contributions (per Week 6 *"Use the Least Autonomy That Works"* — zero un-evaluated LLM prose).

## 2. Data, Features & Temporal Hygiene
- **Sources:** `603,080` SEA departures (`2023-01-01` → `2026-08-31`, BTS On-Time Performance) + free keyless Open-Meteo daily weather for SEA (`47.4502, -122.3088`).
- **Strict Temporal Split:**
  - **Train:** `2023-01-29` → `2024-12-31` (`703` days, `7.8%` High rate)
  - **Validation (model & cost-cutoff tuning):** `2025-01-01` → `2025-12-31` (`365` days, `15.3%` High rate)
  - **Held-Out Test (evaluated ONCE):** `2026-01-01` → `2026-08-31` (`243` days, `18.5%` High rate)
- **Leakage Controls and Limits:** Every lagged/rolling flight feature uses `.shift(1)` (proven bit-for-bit via `+999` perturbation testing; `5/5` automated checks pass in `tests/test_leakage.py`), `StandardScaler` fits strictly inside training pipelines, and no post-departure columns enter the model. Two inputs are not fully available at 6 PM (observed weather and full-day `lag_1`; see failure mode 4), so live 6 PM accuracy will likely be lower than this backtest. Full audit in `docs/LEAKAGE_REPORT.md`.

## 3. Held-Out 2026 Performance (*"Compared to What?"*)

| Track | Model | Held-Out 2026 Metric | vs. 4-Week Rolling Baseline |
|---|---|---|---|
| **Count Forecast** | **Ridge (Selected)** | **MAE `21.0` flights** (`RMSE 31.6`, `R² 0.62`) | Beats 4-wk baseline (`MAE 32.8`, `RMSE 44.8`, `R² 0.23`) by **−36% MAE** |
| **Count Forecast** | Random Forest / XGBoost | MAE `21.2` / `21.5` (`R² 0.59` / `0.57`) | Simple Ridge wins by ~0.2–0.5 flights and extrapolates cleaner under 2026 upward drift |
| **High Alert (`≥150`)** | **Logistic Regression (Selected, cutoff `0.72`)** | **PR-AUC `0.674`** (3.6× base rate `0.185`), **Recall `62.2%`** (28/45), Precision `54.9%`, Flag Rate `21.0%` | Beats 2025-tuned 127-flight rule (`55.6%` recall, `28.8%` flags, `45 FP`) on both false alarms (`23 vs. 45`) and misses (`17 vs. 20`); cuts 243d cost from `$415,000` → **`$331,500`** (**`~$125,422/yr` net savings**, `~15× net ROI` on `$7.8k` Yr-1 cost, paying `$2.5k` on all standby calls) |
| **High Alert (`≥150`)** | Always-Normal (No Alerts) | Accuracy `81.5%`, **Recall `0.0%`** | Classic Week 3 accuracy illusion — misses all 45 High days (`$540,000` cost) |
| **High Alert (`≥150`)** | XGBoost (cutoff `0.62`) | PR-AUC `0.638`, Recall `77.8%`, Flag Rate `26.3%` | Lower cost (`$280,000`, `~$203k/yr` saved) **only if** ops can staff standby crews >26% of days (Week 3 Cost vs. Capacity tension!) |

## 4. Known Failure Modes & Real 2026 Examples
1. **Extreme Out-of-Distribution Snowstorm (`2026-03-13`):** `6.31 in` of snow hit SEA (5.4× the 2023–2025 99th percentile of `1.17 in`), disrupting `371` of `429` departures (`86.5%`) with `172` cancellations — far above the worst day in 2023–2025 training (`262`). Our model correctly flagged `HIGH` (`151` vs. `79` baseline) and fired the automated snow guardrail, but underestimated severity by `220` flights. *(Role 3: add 1-sentence news/operations context.)*
2. **Sudden Non-Weather / Mid-Day Shocks (`2026-07-16` & `2026-08-24`):** `331` disrupted on `2026-07-16` (light rain `0.25 in`, moderate wind `22.6 mph`) and `234` disrupted on `2026-08-24` (`0.00 in` rain). Model called `NORMAL` (`129` and `127`); BTS cause-code audit verifies **2 Alaska IT outages** alongside cascading late-aircraft delays, which are invisible at 6:00 PM the night before.
3. **Extreme Wind Non-Linearity (`2026-03-11`):** `156` disrupted during `57.3 mph` wind gusts + `1.06 in` rain; linear Ridge underpredicted (`74.4`), **but** our automated Out-of-Range Guardrail fired because `57.3 mph` exceeds the 2023–2025 99th percentile.
4. **Operational 6:00 PM Proxy Gaps (Observed Weather & Full-Day `lag_1`) + Two-Days-Back Ridge Check:** Historical weather from Open-Meteo Archive is *observed* daily weather, and date-stamped BTS `lag_1` reflects full-day `t−1` totals rather than ~75–80% completed by 6:00 PM. To gauge how much these gaps could matter, we ran zero-refit Monte Carlo stress tests directly on the frozen 2026 test set (`src/leakage_audit.py`), and a separate Ridge pipeline that skips yesterday's counts (lags from two days back) scored **`MAE 23.5 vs. 33.4`** (`~30%` better):

| 2026 Operational Proxy Sensitivity Check (243 Days) | MAE (vs. `32.8` Baseline) | High-Alert PR-AUC (vs. `0.185` Base) | Takeaway |
|---|---:|---:|---|
| **Observed Archive Benchmark** | **21.02** | **0.674** | Full evening-before feature set (`−36%` MAE vs. baseline) |
| **24-Hr Weather Forecast Noise** *(100 runs: ±3°F, ±35% rain, ±40% snow, ±25% wind)* | **21.13** *(±0.17)* | **0.657** *(62.6% recall)* | Only `+0.11` flight MAE shift; weather is `15.5%` of `|SHAP|` |
| **Zero-Weather Ablation** *(schedule + `.shift(1)` lags + calendar only)* | **21.61** | **0.669** | Still beats 4-week baseline by **−34%**; **84.5%** of `|SHAP|` is non-weather |
| **Combined 6:00 PM Proxy Noise** *(Weather Forecast + ±20% `lag_1` cutoff noise)* | **22.74** *(±0.57)* | **0.586** *(60.7% recall)* | Simulated scenario (assumed error sizes) — **−31%** vs. baseline (`3.2×` base PR-AUC) |

   - *What these checks do not show:* they assume error sizes, so they are sensitivity checks, not a bound on live accuracy; live 6 PM accuracy will likely be lower than this backtest.
   - *Production Pilot Fix:* During a 30-day SEA shadow-mode pilot, log true **6:00 PM partial-day counts (`disrupted_as_of_1800`)** (#1 priority: `lag_1` = `22.2%` of `|SHAP|`) and live **6:00 PM NWS/Open-Meteo 24-hour forecasts** daily, then retrain before full rollout.
   - *Drift:* Median daily disruptions rose `+15%` from `83.5` (`2023–2025`) to `96.0` (`2026`), while input PSI remained low (`0.045–0.090`).

## 5. Stakeholder Harms
- **Frontline Airport & Airline Crews:** Setting the High-alert cutoff too aggressively triggers excessive standby call-ins (`>25%` of days), causing overtime fatigue and schedule whiplash.
- **Passengers (Especially Regional PNW / Alaska Routes):** Missed `HIGH` days leave gate and rebooking desks understaffed, disproportionately stranding connecting passengers on lower-frequency regional flights.

## 6. Guardrails, Oversight & Monitoring (*"Who Catches It?"*)
- **Human-in-the-Loop ("Confirm First"):** The app only *recommends* a staffing tier at 6:00 PM. The duty station manager must confirm standby call-ins by **8:00 PM** after checking live NWS storm advisories and FAA NAS Ground Delay Programs, with a quick **5:00 AM** morning check.
- **Automated Escalation Banner:** Automatically flags `CONFIRM FIRST — ELEVATED GUARDRAIL` whenever any weather/volume input exceeds the 2023–2025 99th percentile (catching events like `2026-03-11`'s `57.3 mph` gusts) or the High-risk probability sits within `±5%` of the alert cutoff.
- **Monitoring & Rollback:** Track rolling 30-day MAE, High-alert recall, standby flag rate, and input PSI monthly; retrain quarterly to absorb seasonal growth; Station Operations Director owns the stop/override switch.
