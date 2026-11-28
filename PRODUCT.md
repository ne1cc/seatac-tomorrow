# PRODUCT.md — Sea-Tac Tomorrow (The Taste & Spec)

## One-Sentence Pitch
Every evening at 6 PM, **Sea-Tac Tomorrow** forecasts how many Seattle-Tacoma (SEA) departures will be delayed 15+ minutes or cancelled tomorrow and gives station operations managers a cost-calibrated **LOW / NORMAL / HIGH** staffing alert backed by plain-English drivers.

## Target User & Decision
- **Named user**: SEA airline station manager (e.g., Alaska Airlines / Delta) or Port of Seattle evening duty operations manager.
- **Decision changed**: At 6 PM tonight, deciding whether to run standard shifts (`NORMAL`), trim discretionary overtime (`LOW`), or call in standby gate agents, ramp crews, and rebooking staff (`HIGH`) for tomorrow morning.
- **What they stop doing**: Relying on gut feel or a flat "same as the last 4 weeks" average that gets blindsided by storms, holiday peaks, and multi-day carryover disruptions.

## Voice, Tone & Banned Jargon
- **Voice**: Calm, operational, concise, executive-ready. Numbers first, plain-English action second.
- **Never show raw ML jargon in the UI or slides without instant translation**:
  - Avoid bare `"log-odds"`, `"SHAP value = +0.42"`, `"PR-AUC = 0.61"`, `"RMSE"`, `"hyperparameters"`, or `"AI-powered"`.
  - Instead write: `"Expected ~168 disrupted flights (±26)"`, `"3.2× better than guessing at spotting High-disruption days"`, `"Driven by 38 mph wind gusts (+34 flights), heavy Friday schedule of 530 departures (+19), and elevated carryover from yesterday (+14)"`.
- **Honesty over hype**: Always display uncertainty/error range and show real failure cases candidly.

## Lean 3-Tab Local Streamlit App (`app.py`)
Runs 100% locally on Demo Day (zero Wi-Fi dependency; live tomorrow weather falls back cleanly to cached forecast if offline):

1. **Tab 1 — Evening Ops Briefing (Live 2:00 Demo Hero)**
   - **Judge 2026 Date Picker** (*"Can you run it on this one?"*): Pick any unseen 2026 date (`Jan–Aug 2026`) → loads strictly evening-before inputs → displays:
     - Large color-coded **LOW / NORMAL / HIGH** staffing alert badge + recommended staffing action.
     - Predicted disrupted flights + simple error band (±1 validation MAE) vs. the 4-week rolling baseline.
     - **1-Sentence Plain-English Driver Brief** + clean **SHAP Waterfall** (top 5 drivers).
     - **Airline Exposure Table** (which carriers — Alaska, Delta, SkyWest, etc. — carry tomorrow's scheduled load).
     - **"Reveal Actual 2026 Outcome"** toggle comparing our prediction vs. what actually happened vs. the 4-week baseline.
   - **Live Tomorrow + What-If Simulator**: Pulls tonight's Open-Meteo SEA forecast for *actual tomorrow*, plus 4 simple sliders (Wind Gust, Rain/Snow, Scheduled Flights, Yesterday's Disruptions) that recompute alert + drivers in <1 second.

2. **Tab 2 — 2026 Scorecard & Business Impact (Exec View)**
   - Model ladder comparison on held-out 2026: **4-Week Baseline** vs. **Ridge Regression** vs. **Random Forest** vs. **XGBoost** (`MAE`, `RMSE`, `High-Alert Recall`, `PR-AUC vs. base rate`, `Estimated Annual Staffing Cost Saved`).
   - **Threshold Dial ("Choose the Cutoff in Dollars")**: Visualizes Week 3's Precision/Recall vs. Threshold trade-off and dollar cost savings vs. default 0.50 cutoff.
   - Interactive 2026 timeline (Actual vs. Predicted vs. 4-Week Baseline).

3. **Tab 3 — Failure Modes, Guardrails & Model Card (Responsible Deployment)**
   - **1-Click Limitation Presets** (for Demo Day's required *"one input that shows a limitation"*): e.g., `2026-03-13` (371 disrupted / 172 cancelled — extreme out-of-distribution shock) + top non-weather miss, explaining why evening-before inputs cannot foresee sudden ATC/IT/carrier meltdowns.
   - **Human-in-the-Loop Guardrail Banner**: Automatically warns `CONFIRM FIRST WITH NWS / FAA NAS BEFORE LOCKING SHIFTS` whenever inputs exceed the 2023–2025 training range or predicted risk sits near the alert cutoff.
   - Embedded 1-page **Deployment Blueprint / Model Card** summary.
