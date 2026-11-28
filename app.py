"""
Sea-Tac Tomorrow — 6:00 PM Evening Operations Briefing (Local Streamlit App).

Intent:
    Provide an offline-safe, executive-ready local Streamlit demo for BUS AN 517
    Team 20 that lets judges pick any unseen 2026 date (or 1-click preset), inspect
    the staffing alert, predicted disruptions vs. 4-week baseline, 1-sentence SHAP
    brief, scheduled carrier load, Week 6 Confirm First guardrail, and reveal the
    actual 2026 outcome live.

Contract:
    - Reads strictly from precomputed local files under artifacts/ (zero network calls
      required during Demo Day; runs in <1 second per date selection).
    - Keeps main briefing view clean and jargon-free; places 2026 Scorecard, interactive
      Week 3 Dollar Threshold Dial, Residual Outlier Plot, Global SHAP Audit, and
      1-Page Model Card in clean bottom expanders.

Limits:
    - Covers all 243 held-out 2026 dates (2026-01-01 to 2026-08-31).
    - Requires running `python -m src.train` first so artifacts/ exist on disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.brief import TIER_ACTIONS, format_feature_value
from src.data import AIRLINE_NAMES, FEATURE_LABELS

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# ---------- Page Configuration & Clean Aviation-Ops CSS ----------
st.set_page_config(
    page_title="Sea-Tac Tomorrow · 6 PM Ops Briefing",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 3.2rem; padding-bottom: 2.2rem; max-width: 1180px; }
      header[data-testid="stHeader"] { background: transparent; }
      .hero-banner {
        background: linear-gradient(135deg, #0F2744 0%, #1B3B66 100%);
        color: #FFFFFF;
        padding: 18px 22px;
        border-radius: 10px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
      }
      .hero-eyebrow {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #5EEAD4;
        font-weight: 700;
        margin-bottom: 2px;
      }
      .hero-title { font-size: 1.65rem; font-weight: 800; margin: 0; line-height: 1.15; }
      .hero-sub { font-size: 0.88rem; color: #CBD5E1; margin-top: 3px; }
      .hero-meta { text-align: right; font-size: 0.8rem; color: #E2E8F0; line-height: 1.45; }
      .alert-card {
        border-radius: 10px;
        padding: 16px 18px;
        border: 1.5px solid #CBD5E1;
        height: 100%;
      }
      .alert-HIGH { background: #FEF2F2; border-color: #EF4444; border-left: 6px solid #DC2626; }
      .alert-NORMAL { background: #FFFBEB; border-color: #F59E0B; border-left: 6px solid #D97706; }
      .alert-LOW { background: #F0FDF4; border-color: #22C55E; border-left: 6px solid #16A34A; }
      .alert-badge {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.6px;
        padding: 3px 10px;
        border-radius: 999px;
        text-transform: uppercase;
        margin-bottom: 6px;
      }
      .badge-HIGH { background: #DC2626; color: #FFFFFF; }
      .badge-NORMAL { background: #D97706; color: #FFFFFF; }
      .badge-LOW { background: #16A34A; color: #FFFFFF; }
      .brief-box {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #0D9488;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 12px 0;
        font-size: 0.98rem;
        color: #0F172A;
      }
      .guardrail-std {
        background: #FFFBEB;
        border: 1px solid #F59E0B;
        border-left: 5px solid #D97706;
        border-radius: 8px;
        padding: 10px 14px;
        color: #78350F;
        font-size: 0.88rem;
        margin-top: 8px;
      }
      .guardrail-esc {
        background: #FEF2F2;
        border: 1.5px solid #DC2626;
        border-left: 6px solid #B91C1C;
        border-radius: 8px;
        padding: 11px 14px;
        color: #7F1D1D;
        font-size: 0.89rem;
        margin-top: 8px;
      }
      .kpi-box {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 3.5px solid #0F2744;
        border-radius: 8px;
        padding: 12px 14px;
      }
      .kpi-val { font-size: 1.55rem; font-weight: 800; color: #0F2744; line-height: 1.15; }
      .kpi-lbl { font-size: 0.78rem; font-weight: 700; color: #475569; text-transform: uppercase; }
      .kpi-sub { font-size: 0.78rem; color: #64748B; margin-top: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_artifacts() -> dict:
    """Load precomputed local artifacts cleanly once per session."""
    meta = json.loads((ARTIFACTS_DIR / "metadata.json").read_text())
    preds = pd.read_csv(ARTIFACTS_DIR / "predictions_2026.csv")
    metrics = pd.read_csv(ARTIFACTS_DIR / "metrics_summary.csv")
    worst = pd.read_csv(ARTIFACTS_DIR / "worst_15_misses_2026.csv")
    shap_reg = pd.read_csv(ARTIFACTS_DIR / "shap_reg_2026.csv")
    daily_feat = pd.read_csv(ARTIFACTS_DIR / "daily_features.csv")
    carrier_daily = pd.read_csv(ARTIFACTS_DIR / "carrier_daily.csv")
    val_probs = pd.read_csv(ARTIFACTS_DIR / "val_2025_probs.csv")
    return {
        "meta": meta,
        "preds": preds,
        "metrics": metrics,
        "worst": worst,
        "shap_reg": shap_reg,
        "daily_feat": daily_feat,
        "carrier_daily": carrier_daily,
        "val_probs": val_probs,
    }


def build_shap_bar_chart(feat_row: pd.Series, shap_row: pd.Series, feature_cols: list[str]) -> go.Figure:
    """Build a crisp horizontal bar chart of the top 5 flight drivers for one day."""
    items = []
    for col in feature_cols:
        sv = float(shap_row[col])
        val_txt = format_feature_value(col, float(feat_row[col]))
        items.append((f"{FEATURE_LABELS.get(col, col)} ({val_txt})", sv))
    items.sort(key=lambda x: abs(x[1]), reverse=True)
    top5 = items[:5][::-1]

    labels = [x[0] for x in top5]
    vals = [x[1] for x in top5]
    colors = ["#DC2626" if v >= 0 else "#0D9488" for v in vals]

    # Add generous horizontal range padding so negative bar text never overlaps y-axis labels
    max_abs = max((abs(v) for v in vals), default=10.0)
    x_min = min(min(vals), 0.0) - max_abs * 0.38
    x_max = max(max(vals), 0.0) + max_abs * 0.32

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.0f} flights" for v in vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=245,
        margin=dict(l=12, r=30, t=10, b=24),
        xaxis_title="Impact on Predicted Disrupted Departures (vs. typical day)",
        yaxis_title="",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(
            range=[x_min, x_max],
            zeroline=True,
            zerolinewidth=1.5,
            zerolinecolor="#64748B",
            gridcolor="#E2E8F0",
        ),
        yaxis=dict(automargin=True),
        font=dict(size=12, color="#1E293B"),
    )
    return fig


def main() -> None:
    """Render the 1-page Sea-Tac Tomorrow Evening Operations Briefing app."""
    if not (ARTIFACTS_DIR / "metadata.json").exists():
        st.error("Artifacts not found. Run `.venv/bin/python -m src.train` first.")
        st.stop()

    data = load_artifacts()
    meta = data["meta"]
    preds = data["preds"]
    metrics = data["metrics"]
    shap_reg = data["shap_reg"]
    daily_feat = data["daily_feat"]
    carrier_daily = data["carrier_daily"]
    feature_cols = meta["feature_cols"]

    # ---------- Header Banner ----------
    st.markdown(
        f"""
        <div class="hero-banner">
          <div>
            <div class="hero-eyebrow">BUS AN 517 · Team 20 · Track A Predictive Product</div>
            <div class="hero-title">✈️ Sea-Tac Tomorrow · 6:00 PM Ops Briefing</div>
            <div class="hero-sub">Next-day SEA departure disruption forecast &amp; cost-calibrated staffing alert</div>
          </div>
          <div class="hero-meta">
            <div><strong>Offline-Safe Held-Out 2026 Test</strong> (243 unseen days)</div>
            <div>Models: <strong>{meta['primary_reg_model']}</strong> (count) · <strong>{meta['primary_clf_model']}</strong> (High alert)</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- 1. Date Picker + 1-Click Judge Presets ----------
    all_dates = preds["Date"].tolist()
    presets = meta["presets"]

    if "selected_date" not in st.session_state:
        st.session_state["selected_date"] = presets["high_catch_date"]

    def _jump_to(target_date: str) -> None:
        st.session_state["selected_date"] = target_date
        st.session_state["reveal_actual"] = False

    pcol1, pcol2, pcol3, pcol4, pcol5 = st.columns([2.0, 0.9, 1.05, 1.2, 1.2])
    with pcol1:
        selected_date = st.selectbox(
            "Target Tomorrow Date (Unseen 2026 Held-Out Test — Evening-Before Inputs Only)",
            options=all_dates,
            key="selected_date",
        )
    with pcol2:
        st.write("")
        st.button("🟢 Calm Day", width="stretch", on_click=_jump_to, args=(presets["calm_date"],))
    with pcol3:
        st.write("")
        st.button("🔴 High-Risk Catch", width="stretch", on_click=_jump_to, args=(presets["high_catch_date"],))
    with pcol4:
        st.write("")
        st.button("❄️ Snow: 2026-03-13", width="stretch", on_click=_jump_to, args=("2026-03-13",))
    with pcol5:
        st.write("")
        st.button("⚠️ Miss: 2026-07-16", width="stretch", on_click=_jump_to, args=("2026-07-16",))

    # Pull selected day's precomputed rows
    day_row = preds.loc[preds["Date"] == selected_date].iloc[0]
    feat_row = daily_feat.loc[daily_feat["Date"] == selected_date].iloc[0]
    shap_row = shap_reg.loc[shap_reg["Date"] == selected_date].iloc[0]
    carr_row = carrier_daily.loc[carrier_daily["Date"] == selected_date].iloc[0]

    tier = str(day_row["pred_tier"])
    val_mae = float(meta["val_primary_mae"])
    pred_cnt = float(day_row["pred_disrupted"])
    base_cnt = float(day_row["baseline_4wk"])
    high_prob = float(day_row["high_risk_prob"])
    cutoff = float(meta["chosen_high_prob_cutoff"])
    sched_flights = int(day_row["scheduled_flights"])

    # ---------- 2. Decision Row: Staffing Alert Badge + Forecast vs. 4-Week Baseline ----------
    c_alert, c_k1, c_k2, c_k3 = st.columns([1.65, 1.0, 1.0, 1.0])

    if tier == "HIGH" and high_prob < cutoff:
        trigger_note = f"Triggered by count forecast ({pred_cnt:.0f} ≥ 150) · Classifier score: {high_prob*100:.0f}% (out-of-range weather)"
    else:
        trigger_note = f"High-Disruption Risk (≥150 flights): <strong>{high_prob*100:.0f}%</strong> &nbsp;·&nbsp; Cost-tuned alert cutoff: <strong>{cutoff*100:.0f}%</strong>"

    with c_alert:
        st.markdown(
            f"""
            <div class="alert-card alert-{tier}">
              <div class="alert-badge badge-{tier}">{tier} STAFFING ALERT</div>
              <div style="font-size:0.95rem; font-weight:700; color:#0F172A; margin-bottom:4px;">
                {TIER_ACTIONS[tier]}
              </div>
              <div style="font-size:0.82rem; color:#475569;">
                {trigger_note}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    delta_vs_base = pred_cnt - base_cnt
    with c_k1:
        st.markdown(
            f"""
            <div class="kpi-box">
              <div class="kpi-lbl">Predicted Disrupted</div>
              <div class="kpi-val">{pred_cnt:.0f} <span style="font-size:0.95rem; color:#64748B;">(±{val_mae:.0f})</span></div>
              <div class="kpi-sub">{delta_vs_base:+.0f} vs. 4-week avg · {pred_cnt/max(sched_flights,1)*100:.0f}% of flights</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_k2:
        st.markdown(
            f"""
            <div class="kpi-box" style="border-top-color:#64748B;">
              <div class="kpi-lbl">4-Week Rolling Baseline</div>
              <div class="kpi-val">{base_cnt:.0f}</div>
              <div class="kpi-sub">Naive "same as last 28 days" bar</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_k3:
        st.markdown(
            f"""
            <div class="kpi-box" style="border-top-color:#0D9488;">
              <div class="kpi-lbl">Tomorrow Scheduled Load</div>
              <div class="kpi-val">{sched_flights}</div>
              <div class="kpi-sub">SEA departures · Gusts {day_row['wind_gust_mph']:.0f} mph · Rain {day_row['precip_in']:.2f} in</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------- 3. Deterministic 1-Sentence Plain-English Executive Brief ----------
    st.markdown(
        f"""
        <div class="brief-box">
          <strong>6:00 PM Executive Brief (Grounded in SHAP — No LLM Guesswork):</strong><br/>
          {day_row['executive_brief']}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- 4. Local SHAP Driver Chart + Scheduled Carrier Exposure ----------
    d_col, c_col = st.columns([1.45, 1.0])
    with d_col:
        st.subheader("Why This Forecast? (Top 5 Evening-Before Drivers)")
        fig_shap = build_shap_bar_chart(feat_row, shap_row, feature_cols)
        st.plotly_chart(fig_shap, width="stretch")

    with c_col:
        st.subheader("Tomorrow's Scheduled Carrier Load")
        carr_rows = []
        for code in ["AS", "DL", "OO", "UA", "WN", "AA", "OTHER"]:
            cnt = int(carr_row[code])
            name = AIRLINE_NAMES.get(code, "Other Airlines")
            carr_rows.append({
                "Airline": name,
                "Scheduled Flights": cnt,
                "Share of SEA": f"{cnt / max(sched_flights, 1) * 100:.1f}%",
            })
        st.dataframe(pd.DataFrame(carr_rows), hide_index=True, width="stretch", height=235)

    # ---------- 5. Week 6 Human-in-the-Loop Guardrail Banner ----------
    g_level = str(day_row["guardrail_level"])
    g_reasons = str(day_row["guardrail_reasons"]) if pd.notna(day_row["guardrail_reasons"]) else ""
    if g_level == "ESCALATE" and g_reasons:
        st.markdown(
            f"""
            <div class="guardrail-esc">
              <strong>⚠️ CONFIRM FIRST — ELEVATED GUARDRAIL TRIGGERED (Week 6 Human-in-the-Loop):</strong>
              {g_reasons}.<br/>
              <em>Required Ops Action:</em> Station manager must verify live NWS storm advisories &amp; FAA Ground Delay Programs before locking 8:00 PM standby shifts.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="guardrail-std">
              <strong>🛡️ Human-in-the-Loop Guardrail (Confirm First):</strong>
              Recommendation only — station manager confirms standby call-ins by 8:00 PM after checking live NWS &amp; FAA NAS advisories (signals outside historical BTS/weather data).
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------- 6. Live Judge Verification Toggle: Reveal Actual 2026 Outcome ----------
    st.markdown("")
    reveal = st.toggle("👁️ Reveal Actual 2026 Outcome (Judge Verification)", key="reveal_actual")
    if reveal:
        actual = int(day_row["actual_disrupted"])
        actual_canc = int(day_row["actual_cancelled"])
        actual_tier = str(day_row["actual_tier"])
        model_err = abs(actual - pred_cnt)
        base_err = abs(actual - base_cnt)
        beat_txt = (
            f"✅ Beat 4-week baseline by {base_err - model_err:.0f} flights"
            if model_err < base_err
            else f"⚠️ Baseline was closer by {model_err - base_err:.0f} flights (honest miss!)"
        )
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Actual Disrupted", f"{actual} flights", f"{actual_canc} cancelled")
        r2.metric("Actual vs. Predicted Tier", f"{actual_tier} (Actual)", f"Model called: {tier}")
        r3.metric("Model Error vs. Baseline Error", f"{model_err:.0f} flights", f"4-Wk Baseline off by {base_err:.0f}")
        r4.info(beat_txt)

        if selected_date == "2026-03-13":
            st.warning(
                "**Honest Limitation #1 — Extreme Out-of-Distribution Snowstorm (2026-03-13):** "
                "6.31 inches of snow hit SEA (5× the 2023–2025 99th percentile), disrupting 371 of 429 flights (86.5%, 172 cancelled). "
                "Our model correctly triggered a HIGH alert (151 vs. 79 baseline) AND fired the elevated snow guardrail, "
                "but underestimated severity by 220 flights because no 2023–2025 training day ever exceeded 262 disruptions."
            )
        elif selected_date == "2026-07-16":
            st.warning(
                "**Honest Limitation #2 — Unforecastable Non-Weather Shock (2026-07-16):** "
                "331 departures were disrupted despite mild summer weather (0.25 in rain, 22.6 mph gusts). "
                "Our model predicted 129 (NORMAL, 63% risk — below our 72% cutoff) because sudden mid-day carrier/ATC "
                "meltdowns are invisible at 6:00 PM the night before. That is why we pair our 6 PM alert with a 5 AM FAA NAS check."
            )

    st.divider()

    # ---------- 7. Clean Bottom Expanders (Scorecard, Threshold Dial, Failure Modes & Model Card) ----------
    with st.expander("📊 2026 Held-Out Scorecard & Week 3 Dollar Threshold Dial (Compared to 4-Week Baseline)"):
        st.caption(
            "All models trained on 2023–2024, tuned strictly on 2025 validation, and evaluated ONCE on held-out Jan–Aug 2026 (243 days)."
        )
        st.markdown("**Regression Track — Predicting Exact Disrupted Count**")
        reg_tbl = metrics[metrics["track"] == "Regression"][
            ["model", "val_mae", "test_mae", "test_rmse", "test_r2", "notes"]
        ].copy()
        reg_tbl["notes"] = reg_tbl["notes"].fillna("")
        reg_tbl = reg_tbl.rename(columns={
            "model": "Model",
            "val_mae": "2025 Val MAE",
            "test_mae": "2026 Test MAE",
            "test_rmse": "2026 RMSE",
            "test_r2": "2026 R²",
            "notes": "Notes",
        })
        for c in ["2025 Val MAE", "2026 Test MAE", "2026 RMSE", "2026 R²"]:
            reg_tbl[c] = reg_tbl[c].map(lambda x: f"{x:.2f}")
        st.dataframe(reg_tbl, hide_index=True, width="stretch")

        st.markdown("**High-Alert Track (≥150 flights) — Imbalanced Metrics & Staffing Cost**")
        clf_tbl = metrics[metrics["track"] == "HighAlert_Clf"][
            ["model", "test_pr_auc", "test_recall", "test_precision", "test_flag_rate", "test_cost_243d", "annualized_savings_vs_base", "notes"]
        ].copy()
        clf_tbl["notes"] = clf_tbl["notes"].fillna("")
        clf_tbl = clf_tbl.rename(columns={
            "model": "Model",
            "test_pr_auc": "PR-AUC",
            "test_recall": "Recall",
            "test_precision": "Precision",
            "test_flag_rate": "Flag Rate",
            "test_cost_243d": "2026 Cost (243d)",
            "annualized_savings_vs_base": "Annualized Savings",
            "notes": "Notes",
        })
        clf_tbl["PR-AUC"] = clf_tbl["PR-AUC"].map(lambda x: f"{x:.3f}")
        for c in ["Recall", "Precision", "Flag Rate"]:
            clf_tbl[c] = clf_tbl[c].map(lambda x: f"{x * 100:.1f}%")
        clf_tbl["2026 Cost (243d)"] = clf_tbl["2026 Cost (243d)"].map(lambda x: f"${x:,.0f}")
        clf_tbl["Annualized Savings"] = clf_tbl["Annualized Savings"].map(lambda x: f"${x:+,.0f}/yr")
        st.dataframe(clf_tbl, hide_index=True, width="stretch")

        # Interactive Week 3 Dollar Cost Sensitivity Check
        st.markdown("**Week 3 Interactive Cost Check — Choose the Cutoff in Dollars (Held-Out 2026)**")
        cc1, cc2, cc3 = st.columns(3)
        c_fn = cc1.number_input("Cost of Missed HIGH Day (FN, $)", min_value=2000, max_value=50000, value=int(meta["cost_fn"]), step=1000)
        c_fp = cc2.number_input("Cost of Standby Call-In (FP, $)", min_value=500, max_value=15000, value=int(meta["cost_fp"]), step=500)
        t_dial = cc3.slider("Alert Probability Cutoff (Dial)", 0.15, 0.90, float(meta["chosen_high_prob_cutoff"]), 0.02)

        y_true = (preds["actual_tier"] == "HIGH").astype(int).to_numpy()
        y_pred_dial = (preds["high_risk_prob"].to_numpy() >= t_dial).astype(int)
        tp = int(((y_true == 1) & (y_pred_dial == 1)).sum())
        fn = int(((y_true == 1) & (y_pred_dial == 0)).sum())
        fp = int(((y_true == 0) & (y_pred_dial == 1)).sum())
        tn = int(((y_true == 0) & (y_pred_dial == 0)).sum())
        dial_cost = fp * c_fp + fn * c_fn

        base_pred = (preds["baseline_4wk"].to_numpy() >= meta["high_threshold_flights"]).astype(int)
        b_fn = int(((y_true == 1) & (base_pred == 0)).sum())
        b_fp = int(((y_true == 0) & (base_pred == 1)).sum())
        base_cost = b_fp * c_fp + b_fn * c_fn
        ann_save = (base_cost - dial_cost) * (365.0 / len(preds))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("High-Alert Recall", f"{tp / max(tp + fn, 1):.1%}", f"Caught {tp}/{tp+fn} High days")
        m2.metric("Standby Flag Rate", f"{y_pred_dial.mean():.1%}", f"{fp} standby false alarms")
        m3.metric("2026 Cost (243d)", f"${dial_cost:,.0f}", f"vs. ${base_cost:,.0f} baseline")
        m4.metric("Annualized Savings", f"${ann_save:,.0f}/yr", "vs. 4-week rolling baseline")

        # 2026 Timeline Plot
        fig_tl = go.Figure()
        fig_tl.add_trace(go.Scatter(x=preds["Date"], y=preds["actual_disrupted"], name="Actual Disrupted", line=dict(color="#94A3B8", width=1.4)))
        fig_tl.add_trace(go.Scatter(x=preds["Date"], y=preds["baseline_4wk"], name="4-Wk Baseline", line=dict(color="#D97706", width=1.5, dash="dot")))
        fig_tl.add_trace(go.Scatter(x=preds["Date"], y=preds["pred_disrupted"], name=f"{meta['primary_reg_model']} Forecast", line=dict(color="#0F2744", width=2.0)))
        fig_tl.add_hline(
            y=meta["high_threshold_flights"],
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="HIGH Alert (150)",
            annotation_position="top left",
        )
        fig_tl.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=25, b=20),
            yaxis_title="Disrupted Departures / Day",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_tl, width="stretch")

    with st.expander("🛡️ Failure Modes, Residual Outlier Audit, Drift (PSI) & 1-Page Model Card"):
        f1, f2 = st.columns(2)
        with f1:
            st.markdown("**Week 2 Residual Outlier Plot (2026 Held-Out Test)**")
            fig_res = go.Figure()
            fig_res.add_trace(
                go.Scatter(
                    x=preds["pred_disrupted"],
                    y=preds["model_error"],
                    mode="markers",
                    text=preds["Date"],
                    marker=dict(
                        color=np.where(preds["abs_error"] >= 60, "#DC2626", "#0D9488"),
                        size=7,
                        opacity=0.8,
                    ),
                )
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color="#64748B")
            fig_res.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=10, b=20),
                xaxis_title="Predicted Disrupted Flights",
                yaxis_title="Residual (Actual − Predicted)",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_res, width="stretch")

        with f2:
            st.markdown("**Week 4 Global Driver Audit (Mean |SHAP| Across 2026)**")
            mean_abs = shap_reg[feature_cols].abs().mean().sort_values(ascending=False).head(8)[::-1]
            fig_glob = go.Figure(
                go.Bar(
                    x=mean_abs.values,
                    y=[FEATURE_LABELS.get(c, c) for c in mean_abs.index],
                    orientation="h",
                    marker_color="#0F2744",
                )
            )
            fig_glob.update_layout(
                height=260,
                margin=dict(l=10, r=20, t=10, b=20),
                xaxis_title="Avg |Impact| (Disrupted Flights)",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_glob, width="stretch")

        st.markdown("**Top 10 Worst 2026 Misses (For Role 3 Failure Audit)**")
        st.dataframe(
            data["worst"][["Date", "actual_disrupted", "pred_disrupted", "baseline_4wk", "actual_tier", "pred_tier", "wind_gust_mph", "precip_in"]].head(10),
            hide_index=True,
            width="stretch",
        )

        st.markdown(
            f"""
            **Week 1 Drift Check (2023–2025 vs. 2026):** Median disrupted departures rose from
            **{meta['train_median_disrupted']:.1f} → {meta['test_median_disrupted']:.1f} (+{(meta['test_median_disrupted']/meta['train_median_disrupted']-1)*100:.0f}%)**.
            Input PSI scores: `{meta['psi_2026_vs_train']}` *(note: historical Open-Meteo weather is observed; live 6 PM production uses 24-hour forecasts)*.
            """
        )


if __name__ == "__main__":
    main()
