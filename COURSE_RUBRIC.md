# COURSE_RUBRIC.md — Distilled BUS AN 517 Playbook

Distilled directly from Dr. Farah Akoum's Weeks 1–6 slides, Teacher Key grading rubrics, and `Final Project & Demo Day — Team Guide (2).docx`. Use this to keep our technical depth, vocabulary, and deliverables 100% aligned with what the course actually grades.

---

## 1. Exact Course Toolkit & Vocabulary (Weeks 1–6)

| Week | Course Topic | Exact Methods & Habits Graded in Teacher Keys | How We Apply It in Sea-Tac Tomorrow |
|---|---|---|---|
| **W1** | Evaluation & Experimentation | **4-Stage Lifecycle**: Pre-Training Audit → Offline Validation (CV) → Held-Out Test (no peeking) → Production Drift (PSI). Mantra: ***"Compared to what?"*** Translate stats into dollars/month with assumptions stated. | Strict `2023–2024` train / `2025` val / `2026` held-out test split; document 2026 +15% baseline drift; compare every metric against the 4-week rolling baseline. |
| **W2** | Regression ("How Much") | Baseline ("predict average") → Simple Linear → Full OLS → Residual Plot (outlier trap, e.g., Zillow iBuying) → `Ridge` / `Lasso` + 5-Fold CV (`RMSE`, `R²`). | Predict next-day disrupted flight count (`MAE`, `RMSE`); show Residual Plot highlighting extreme 2026 outliers (`2026-03-13`, `2026-07-16`); benchmark Ridge vs. tree models. |
| **W3** | Classification & Asymmetric Costs ("Which One") | `LogisticRegression` vs. `DecisionTree`, class imbalance (`class_weight="balanced"`), **Precision & Recall vs. Threshold dial**, **ROC-AUC vs. PR-AUC (vs. base rate)**, **Choose the Cutoff in Dollars** (`[[TN, FP], [FN, TP]]`), and **Cost vs. Capacity tension** (can ops actually staff the number of alerts triggered?). | Predict `HIGH` disruption alert days; never lead with accuracy; plot Precision/Recall vs. Threshold; pick cutoff on 2025 val balancing asymmetric staffing costs (`FN` understaffing ≫ `FP` standby) **against realistic standby-crew capacity**. |
| **W4** | Ensembles, Boosting & Explainability | `RandomForest` vs. **`XGBoost`** (`scale_pos_weight` + `early_stopping_rounds`, honest about small margins!), **Local SHAP Waterfall** (`shap.plots.waterfall` — *"The VP wants one sentence, not an AUC. SHAP gives you the sentence."*), **Global SHAP Beeswarm** (`shap.plots.beeswarm`) audit. | Train RF & XGBoost (using exact W4 idioms); generate 1-sentence operational driver brief naming top 2–3 SHAP features **with actual values & direction**; run global SHAP beeswarm audit to verify sensible drivers. |
| **W5** | LLMs & Automation | Prompt spec (role/task/context/format/unsure), guardrails, **Golden Set** evaluation if using an LLM. | Deliberately avoid un-evaluated LLM prose (don't ship Ollama without a Golden Set); keep brief deterministic and grounded. |
| **W6** | Agents & Responsible Deployment | **"Use the Least Autonomy That Works"** (workflow > agent for fixed steps), **Human-in-the-Loop (Confirm First)** for high-cost actions, **1-Page Deployment Blueprint** (*Job & User, What it does, What it can touch, How we know, Who is watching*). | Deterministic forecasting workflow (not an autonomous agent); mandatory 8 PM station manager **Confirm First** before calling in standby shifts; include 1-page Deployment Blueprint / Model Card. |

---

## 2. Common Grading Red Flags From Teacher Keys (Never Do These!)
- Reporting accuracy on an imbalanced target without comparing to the always-"no" majority baseline.
- Quoting PR-AUC or RMSE with no baseline (*"Compared to what?"*).
- Swapping `FP` and `FN` when unpacking `confusion_matrix` (`[[TN, FP], [FN, TP]]`).
- Justifying a classification cutoff with F1 or accuracy instead of **dollars / operational cost**.
- Writing a SHAP explanation without **actual feature values and direction** (or quoting raw log-odds without plain English).
- Claiming *"no limitations"* or generic bias boilerplate without real examples from the test set.
- Letting the demo fail on an unseen input or running past the strict **5:00** Demo Day cutoff.

---

## 3. Demo Day 40-Point Judging Rubric & Clock

| Category | Pts | What Earns Full Marks | Judge Will Ask |
|---|---:|---|---|
| **Business Framing & Problem Fit** | 10 | Named user, exact decision, cost of today's way (`$`, hours, errors), clear reason ML beats a rule/spreadsheet. | *"Who uses this on Monday morning, and what do they stop doing?"* |
| **Technical Execution** | 10 | Method fits data, clean train/val/test with zero leakage, baseline beaten, cost-aligned metric. | *"How do you know it works, and compared to what?"* |
| **Live Demo** | 5 | Runs live on unseen/judge-suggested input in <1 min; recorded ≤60s backup ready. | *"Can you run it on this one?"* |
| **Responsible Deployment** | 5 | 2–3 real failure modes with examples, stakeholder harm analysis, HITL guardrail, Model Card. | *"What does it get wrong, and who catches it?"* |
| **Presentation** | 10 | Clear exec story (problem → approach → result → impact → ask), numbers in business terms, all 5 speak, on time. | *"What should I decide, and what would it cost to scale?"* |

### Strict 5-Minute Presentation Budget (+ 2:00 Judge Q&A)
- **0:00–0:30** Problem & user (who, what 6 PM decision, what mistakes cost today)
- **0:30–1:00** Approach (data + model ladder in one picture, why ML fits)
- **1:00–3:00** Live demo (**1 real unseen 2026 input → output**, then **1 input showing a real limitation**)
- **3:00–4:00** Results & risks (2026 metrics & `$` vs. 4-week baseline; failure modes + HITL guardrail)
- **4:00–4:30/5:00** Business impact, scaling/pilot ask (aim for **4:45** for a 15-sec buffer)

### Required Pre-Demo Submission (Due Fri, Dec 4)
1. Short executive deck (5–8 slides, preloaded on shared laptop)
2. 1-page Model Card / Deployment Blueprint (`MODEL_CARD.md`)
3. Link to working product (GitHub repo / app)
4. Backup demo video (≤60 sec) on hand for Demo Day
