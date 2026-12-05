"""
Sea-Tac Tomorrow — 6:00 PM Evening Operations Briefing (Local & Cloud Streamlit App).

Intent:
    Provide an offline-safe, executive-ready Streamlit demo for BUS AN 517 Team 20
    supporting BOTH:
      1. Held-Out 2026 Backtest (243 unseen days + 4 judge presets + Reveal Actual toggle), and
      2. Live Tomorrow & What-If Simulator (real-time Ridge + LogisticRegression inference
         on any custom schedule/weather scenario or tonight's live Open-Meteo SEA forecast).

Contract:
    - Held-Out 2026 mode reads strictly from local artifacts/ (100% offline-safe).
    - Live Tomorrow / What-If mode loads frozen artifacts/reg_model.joblib and
      artifacts/clf_model.joblib for <50ms live inference; optional Open-Meteo fetch
      degrades gracefully if offline.
    - Surfaces Week 3 Precision/Recall + Dollar Cost curves, [[TN, FP], [FN, TP]]
      confusion matrix, 24-Hr Forecast-Noise Stress Test, Week 2 Residual Outlier Plot,
      Week 4 Global SHAP Audit, and Week 1 Drift (PSI) in clean bottom expanders.

Limits:
    - Requires running `python -m src.train` first so artifacts/ exist on disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.brief import TIER_ACTIONS, format_feature_value
from src.data import AIRLINE_NAMES, FEATURE_LABELS
from src.live import (
    TIER_HEADCOUNT,
    build_live_feature_row,
    fetch_live_tomorrow_weather,
    score_live_scenario,
    seattle_tomorrow,
)

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# What-If weather slider ranges (low, high). The live-forecast fetch caps values to these
# too: Streamlit raises and blanks the page when a slider's value is outside its range.
# The temperature ranges cover every 2023–2026 SEA day in daily_features.csv.
WI_RANGES = {
    "wi_gust": (5, 65),
    "wi_precip": (0.0, 3.0),
    "wi_snow": (0.0, 8.0),
    "wi_tmin": (10, 70),
    "wi_tmax": (20, 100),
}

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
      .block-container { padding-top: 2.8rem; padding-bottom: 2.2rem; max-width: 1180px; }
      header[data-testid="stHeader"] { background: transparent; }
      .hero-banner {
        background: linear-gradient(135deg, #0F2744 0%, #1B3B66 100%);
        color: #FFFFFF;
        padding: 18px 22px;
        border-radius: 10px;
        margin: 0;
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
      .decision-grid {
        display: grid;
        grid-template-columns: 1.75fr 1fr 1fr 1fr;
        gap: 1rem;
        align-items: stretch;
        width: 100%;
      }
      .reveal-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
        align-items: stretch;
        width: 100%;
      }
      @media (max-width: 960px) {
        .decision-grid, .reveal-grid {
          grid-template-columns: repeat(2, 1fr);
        }
      }
      @media (max-width: 600px) {
        .decision-grid, .reveal-grid {
          grid-template-columns: 1fr;
        }
      }
      .alert-card {
        border-radius: 10px;
        padding: 14px 16px;
        border: 1.5px solid #CBD5E1;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 10px;
        min-height: 100%;
        box-sizing: border-box;
      }
      .alert-HIGH { background: #FEF2F2; border-color: #EF4444; border-left: 6px solid #DC2626; }
      .alert-NORMAL { background: #FFFBEB; border-color: #F59E0B; border-left: 6px solid #D97706; }
      .alert-LOW { background: #F0FDF4; border-color: #22C55E; border-left: 6px solid #16A34A; }
      .alert-badge {
        display: inline-block;
        font-size: 0.76rem;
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
      .alert-footer {
        font-size: 0.80rem;
        color: #475569;
        padding-top: 8px;
        border-top: 1px solid rgba(15, 23, 42, 0.08);
      }
      .brief-box {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #0D9488;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 0;
        font-size: 0.95rem;
        line-height: 1.48;
        color: #0F172A;
      }
      .guardrail-std {
        background: #FFFBEB;
        border: 1px solid #F59E0B;
        border-left: 5px solid #D97706;
        border-radius: 8px;
        padding: 11px 14px;
        color: #78350F;
        font-size: 0.88rem;
        line-height: 1.45;
        margin: 0;
      }
      .guardrail-esc {
        background: #FEF2F2;
        border: 1.5px solid #DC2626;
        border-left: 6px solid #B91C1C;
        border-radius: 8px;
        padding: 11px 14px;
        color: #7F1D1D;
        font-size: 0.89rem;
        line-height: 1.45;
        margin: 0;
      }
      .kpi-box {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 3.5px solid #0F2744;
        border-radius: 8px;
        padding: 14px 14px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 10px;
        min-height: 100%;
        box-sizing: border-box;
      }
      .kpi-val { font-size: 1.65rem; font-weight: 800; color: #0F2744; line-height: 1.15; margin-top: 4px; }
      .kpi-lbl { font-size: 0.76rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.3px; }
      .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        line-height: 1.35;
        padding-top: 8px;
        border-top: 1px solid #F1F5F9;
      }
      .panel-title {
        font-size: 1.18rem;
        font-weight: 700;
        color: #0F2744;
        line-height: 1.25;
        margin: 0 0 0.4rem 0;
      }
      .picker-lbl {
        font-size: 0.84rem;
        font-weight: 600;
        color: #475569;
        line-height: 1.5;
        margin: 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }
      /* Match selectbox label-to-input gap (4px) on labeled preset picker columns */
      div[data-testid="stColumn"]:has(.picker-lbl) > div[data-testid="stVerticalBlock"] {
        gap: 0.25rem;
      }
      /* Keep preset / action buttons single-line and uniform height */
      div[data-testid="stButton"] > button {
        white-space: nowrap;
        min-height: 2.5rem;
      }
      /* Align chart box border with right-hand dataframe border */
      div[data-testid="stHorizontalBlock"]:has(.driver-panel-anchor) div[data-testid="stPlotlyChart"] {
        border: 1px solid rgba(49, 51, 63, 0.16);
        border-radius: 8px;
        overflow: hidden;
        background: #FFFFFF;
      }
      /* Neutralize Streamlit's -1rem Markdown bottom margin on custom HTML blocks so vertical gaps stay uniform */
      div[data-testid="stMarkdownContainer"]:has(> .hero-banner, > .decision-grid, > .reveal-grid, > .brief-box, > .guardrail-std, > .guardrail-esc, > .panel-title, > .picker-lbl) {
        margin-bottom: 0 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_artifacts() -> dict:
    """Load precomputed local CSVs and metadata once per session."""
    meta = json.loads((ARTIFACTS_DIR / "metadata.json").read_text())
    preds = pd.read_csv(ARTIFACTS_DIR / "predictions_2026.csv")
    metrics = pd.read_csv(ARTIFACTS_DIR / "metrics_summary.csv")
    worst = pd.read_csv(ARTIFACTS_DIR / "worst_15_misses_2026.csv")
    shap_reg = pd.read_csv(ARTIFACTS_DIR / "shap_reg_2026.csv")
    daily_feat = pd.read_csv(ARTIFACTS_DIR / "daily_features.csv")
    carrier_daily = pd.read_csv(ARTIFACTS_DIR / "carrier_daily.csv")
    leak_csv_path = ARTIFACTS_DIR / "leakage_audit.csv"
    leak_json_path = ARTIFACTS_DIR / "leakage_audit.json"
    leak_audit_df = pd.read_csv(leak_csv_path) if leak_csv_path.exists() else None
    leak_audit_meta = json.loads(leak_json_path.read_text()) if leak_json_path.exists() else None
    return {
        "meta": meta,
        "preds": preds,
        "metrics": metrics,
        "worst": worst,
        "shap_reg": shap_reg,
        "daily_feat": daily_feat,
        "carrier_daily": carrier_daily,
        "leak_audit_df": leak_audit_df,
        "leak_audit_meta": leak_audit_meta,
    }


@st.cache_resource
def load_models() -> tuple:
    """Load frozen Ridge & LogisticRegression pipelines once for live What-If inference."""
    reg = joblib.load(ARTIFACTS_DIR / "reg_model.joblib")
    clf = joblib.load(ARTIFACTS_DIR / "clf_model.joblib")
    return reg, clf


def build_shap_bar_chart(feat_row: pd.Series, shap_row: pd.Series, feature_cols: list[str]) -> go.Figure:
    """Build a horizontal bar chart of the top 5 flight drivers with padded non-overlapping labels."""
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

    # Symmetric range padding ensures negative bar text never overlaps y-axis labels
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
        height=292,
        margin=dict(l=12, r=28, t=14, b=40),
        xaxis_title="Predicted Flight Impact (vs. typical day)",
        yaxis_title="",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(
            range=[x_min, x_max],
            zeroline=True,
            zerolinewidth=1.5,
            zerolinecolor="#64748B",
            gridcolor="#E2E8F0",
            title_font=dict(size=11.5),
        ),
        yaxis=dict(automargin=True),
        font=dict(size=12, color="#1E293B"),
    )
    return fig


def render_briefing_body(
    tier: str,
    pred_cnt: float,
    base_cnt: float,
    high_prob: float,
    cutoff: float,
    val_mae: float,
    sched_flights: int,
    wind_gust: float,
    precip_in: float,
    snow_in: float,
    brief_text: str,
    feat_row: pd.Series,
    shap_row: pd.Series,
    feature_cols: list[str],
    carrier_df: pd.DataFrame,
    g_level: str,
    g_reasons: str,
) -> None:
    """Render the unified 6:00 PM Ops Briefing layout shared by Backtest and Live What-If modes."""
    # 1. Decision Row: Equal-height CSS Grid (Alert Card + 3 KPI Cards)
    if tier == "HIGH" and high_prob < cutoff:
        # The count model alone raised HIGH. Weather is not always the reason (e.g. 2026-07-23
        # is mild), so state the one fact that is always true here.
        trigger_note = (
            f"Triggered by count forecast ({pred_cnt:.0f} ≥ 150) · "
            f"Classifier score: {high_prob * 100:.0f}% (below the {cutoff * 100:.0f}% cutoff)"
        )
    else:
        trigger_note = (
            f"High-Disruption Risk (≥150 flights): <strong>{high_prob * 100:.0f}%</strong>"
            f" &nbsp;·&nbsp; Cost-tuned cutoff: <strong>{cutoff * 100:.0f}%</strong>"
        )

    delta_vs_base = pred_cnt - base_cnt
    wx_detail = (
        f"Gusts {wind_gust:.0f} mph · Snow {snow_in:.2f} in"
        if snow_in > 0.05
        else f"Gusts {wind_gust:.0f} mph · Rain {precip_in:.2f} in"
    )

    st.markdown(
        f"""
        <div class="decision-grid">
          <div class="alert-card alert-{tier}">
            <div>
              <div class="alert-badge badge-{tier}">{tier} STAFFING ALERT</div>
              <div style="font-size:0.95rem; font-weight:700; color:#0F172A; margin-bottom:5px; line-height:1.3;">
                {TIER_ACTIONS[tier]}
              </div>
              <div style="font-size:0.83rem; color:#0F2744; line-height:1.38;">
                <strong>Shift Headcount:</strong> {TIER_HEADCOUNT[tier]}
              </div>
            </div>
            <div class="alert-footer">{trigger_note}</div>
          </div>

          <div class="kpi-box">
            <div>
              <div class="kpi-lbl">Predicted Disrupted</div>
              <div class="kpi-val">{pred_cnt:.0f} <span style="font-size:0.95rem; font-weight:700; color:#64748B;">(±{val_mae:.0f})</span></div>
            </div>
            <div class="kpi-sub">{delta_vs_base:+.0f} vs. 4-week avg · {pred_cnt / max(sched_flights, 1) * 100:.0f}% of flights</div>
          </div>

          <div class="kpi-box" style="border-top-color:#64748B;">
            <div>
              <div class="kpi-lbl">4-Week Rolling Baseline</div>
              <div class="kpi-val">{base_cnt:.0f}</div>
            </div>
            <div class="kpi-sub">Naive "same as last 28 days" bar</div>
          </div>

          <div class="kpi-box" style="border-top-color:#0D9488;">
            <div>
              <div class="kpi-lbl">Tomorrow Scheduled Load</div>
              <div class="kpi-val">{sched_flights}</div>
            </div>
            <div class="kpi-sub">SEA departures · {wx_detail}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Deterministic 1-Sentence Plain-English Executive Brief
    st.markdown(
        f"""
        <div class="brief-box">
          <strong>6:00 PM Executive Brief (Grounded in SHAP — Zero LLM Hallucination):</strong><br/>
          {brief_text}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3. Local SHAP Driver Chart + Carrier Exposure with Estimated Disrupted Share
    d_col, c_col = st.columns([1.38, 1.02], vertical_alignment="top")
    with d_col:
        st.markdown(
            '<div class="panel-title driver-panel-anchor">Why This Forecast? (Top 5 Evening-Before Drivers)</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_shap_bar_chart(feat_row, shap_row, feature_cols), width="stretch")

    with c_col:
        st.markdown(
            '<div class="panel-title">Tomorrow\'s Carrier Load &amp; Est. Impact</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(carrier_df, hide_index=True, width="stretch", height=292)

    # 4. Week 6 Human-in-the-Loop Guardrail Banner
    if g_level == "ESCALATE" and g_reasons:
        st.markdown(
            f"""
            <div class="guardrail-esc">
              <strong>⚠️ CONFIRM FIRST — ELEVATED GUARDRAIL TRIGGERED (Human-in-the-Loop):</strong>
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


def main() -> None:
    """Render the Sea-Tac Tomorrow app with Held-Out 2026 Backtest and Live What-If modes."""
    if not (ARTIFACTS_DIR / "metadata.json").exists():
        st.error("Artifacts not found. Run `.venv/bin/python -m src.train` first.")
        st.stop()

    data = load_artifacts()
    reg_model, clf_model = load_models()
    meta = data["meta"]
    preds = data["preds"]
    metrics = data["metrics"]
    shap_reg = data["shap_reg"]
    daily_feat = data["daily_feat"]
    carrier_daily = data["carrier_daily"]
    feature_cols = meta["feature_cols"]
    val_mae = float(meta["val_primary_mae"])
    cutoff = float(meta["chosen_high_prob_cutoff"])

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
            <div><strong>243 Unseen 2026 Days</strong> + <strong>Live What-If Inference</strong></div>
            <div>Models: <strong>{meta['primary_reg_model']}</strong> (count) · <strong>{meta['primary_clf_model']}</strong> (High alert)</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- Mode Switcher ----------
    mode = st.radio(
        "Demo Mode",
        options=[
            "📅 Held-Out 2026 Backtest (Unseen Test Set)",
            "🎛️ Live Tomorrow & What-If Simulator (Real-Time Model Inference)",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    # ==========================================================================
    # MODE 1: HELD-OUT 2026 BACKTEST
    # ==========================================================================
    if mode.startswith("📅"):
        all_dates = preds["Date"].tolist()
        presets = meta["presets"]

        if "selected_date" not in st.session_state:
            st.session_state["selected_date"] = presets["high_catch_date"]

        def _hide_reveal() -> None:
            # Every new date starts with its actual outcome hidden, however it was picked.
            st.session_state["reveal_actual"] = False

        def _jump_to(target_date: str) -> None:
            st.session_state["selected_date"] = target_date
            _hide_reveal()

        pcol1, pcol2, pcol3, pcol4, pcol5 = st.columns([1.95, 1.02, 1.14, 1.17, 1.17], vertical_alignment="bottom")
        with pcol1:
            selected_date = st.selectbox(
                "Target Tomorrow Date (2026 Held-Out)",
                options=all_dates,
                key="selected_date",
                on_change=_hide_reveal,
            )
        with pcol2:
            st.markdown('<div class="picker-lbl">Low Alert · Mar 5</div>', unsafe_allow_html=True)
            st.button(
                "🟢 Calm Day",
                width="stretch",
                on_click=_jump_to,
                args=(presets["calm_date"],),
                help="2026-03-05: Quiet LOW-alert day (52 predicted vs. 52 actual; 4-wk baseline 66).",
            )
        with pcol3:
            st.markdown('<div class="picker-lbl">Carryover Hit · Mar 14</div>', unsafe_allow_html=True)
            st.button(
                "🔴 High-Risk Catch",
                width="stretch",
                on_click=_jump_to,
                args=(presets["high_catch_date"],),
                help="2026-03-14: Catches post-storm carryover surge (196 predicted vs. 187 actual; baseline missed at 90).",
            )
        with pcol4:
            st.markdown('<div class="picker-lbl">Extreme Snow · Limit</div>', unsafe_allow_html=True)
            st.button(
                "❄️ Snow: 2026-03-13",
                width="stretch",
                on_click=_jump_to,
                args=("2026-03-13",),
                help="2026-03-13: 6.31 in snowstorm — fires HIGH alert & guardrail, but underpredicts severity (151 vs. 371).",
            )
        with pcol5:
            st.markdown('<div class="picker-lbl">Unseen Storm · Limit</div>', unsafe_allow_html=True)
            st.button(
                "⚠️ Miss: 2026-07-16",
                width="stretch",
                on_click=_jump_to,
                args=("2026-07-16",),
                help="2026-07-16: Unseen afternoon thunderstorm & FAA ground stop — missed at 129 NORMAL vs. 331 actual.",
            )

        day_row = preds.loc[preds["Date"] == selected_date].iloc[0]
        feat_row = daily_feat.loc[daily_feat["Date"] == selected_date].iloc[0]
        shap_row = shap_reg.loc[shap_reg["Date"] == selected_date].iloc[0]
        carr_row = carrier_daily.loc[carrier_daily["Date"] == selected_date].iloc[0]

        sched_flights = int(day_row["scheduled_flights"])
        pred_cnt = float(day_row["pred_disrupted"])
        carr_rows = []
        for code in ["AS", "DL", "OO", "UA", "WN", "AA", "OTHER"]:
            cnt = int(carr_row[code])
            share = cnt / max(sched_flights, 1)
            carr_rows.append({
                "Airline": AIRLINE_NAMES.get(code, "Other Airlines"),
                "Scheduled Flights": cnt,
                "Share of SEA": f"{share * 100:.1f}%",
                "Est. Disrupted": int(round(pred_cnt * share)),
            })

        render_briefing_body(
            tier=str(day_row["pred_tier"]),
            pred_cnt=pred_cnt,
            base_cnt=float(day_row["baseline_4wk"]),
            high_prob=float(day_row["high_risk_prob"]),
            cutoff=cutoff,
            val_mae=val_mae,
            sched_flights=sched_flights,
            wind_gust=float(day_row["wind_gust_mph"]),
            precip_in=float(day_row["precip_in"]),
            snow_in=float(day_row["snow_in"]),
            brief_text=str(day_row["executive_brief"]),
            feat_row=feat_row,
            shap_row=shap_row,
            feature_cols=feature_cols,
            carrier_df=pd.DataFrame(carr_rows),
            g_level=str(day_row["guardrail_level"]),
            g_reasons=str(day_row["guardrail_reasons"]) if pd.notna(day_row["guardrail_reasons"]) else "",
        )

        # Live Judge Verification Toggle
        reveal = st.toggle("👁️ Reveal Actual 2026 Outcome (Judge Verification)", key="reveal_actual")
        if reveal:
            actual = int(day_row["actual_disrupted"])
            actual_canc = int(day_row["actual_cancelled"])
            actual_tier = str(day_row["actual_tier"])
            base_cnt = float(day_row["baseline_4wk"])
            tier = str(day_row["pred_tier"])
            model_err = abs(actual - pred_cnt)
            base_err = abs(actual - base_cnt)
            # A gap that rounds to 0 is a tie; calling it a win or a loss by "0 flights"
            # misreads days like the 2026-07-16 miss (202.0 vs 202.2 flights off).
            if round(abs(base_err - model_err)) == 0:
                beat_txt = "≈ Tied with the 4-week baseline (within 1 flight)"
                beat_accent, beat_bg, beat_badge = "#0F2744", "#F8FAFC", "MATCHED BASELINE"
            elif model_err < base_err:
                beat_txt = f"Beat 4-week baseline by {base_err - model_err:.0f} flights"
                beat_accent, beat_bg, beat_badge = "#16A34A", "#F0FDF4", "OUTPERFORMED"
            else:
                beat_txt = f"Baseline was closer by {model_err - base_err:.0f} flights (honest miss!)"
                beat_accent, beat_bg, beat_badge = "#D97706", "#FFFBEB", "HONEST MISS"
            st.markdown(
                f"""
                <div class="reveal-grid">
                  <div class="kpi-box">
                    <div>
                      <div class="kpi-lbl">Actual Disrupted</div>
                      <div class="kpi-val">{actual} <span style="font-size:0.95rem; font-weight:700; color:#64748B;">flights</span></div>
                    </div>
                    <div class="kpi-sub">{actual_canc} cancelled departures</div>
                  </div>
                  <div class="kpi-box" style="border-top-color:#0D9488;">
                    <div>
                      <div class="kpi-lbl">Actual vs. Predicted Tier</div>
                      <div class="kpi-val">{actual_tier}</div>
                    </div>
                    <div class="kpi-sub">Model called: <strong>{tier}</strong></div>
                  </div>
                  <div class="kpi-box" style="border-top-color:#64748B;">
                    <div>
                      <div class="kpi-lbl">Model vs. Baseline Error</div>
                      <div class="kpi-val">{model_err:.0f} <span style="font-size:0.95rem; font-weight:700; color:#64748B;">flights</span></div>
                    </div>
                    <div class="kpi-sub">4-Wk Baseline off by {base_err:.0f} flights</div>
                  </div>
                  <div class="kpi-box" style="border-top-color:{beat_accent}; background:{beat_bg};">
                    <div>
                      <div class="kpi-lbl">Benchmark Check</div>
                      <div class="kpi-val" style="font-size:1.25rem; color:{beat_accent};">{beat_badge}</div>
                    </div>
                    <div class="kpi-sub" style="color:#0F172A;">{beat_txt}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if selected_date == "2026-03-13":
                st.warning(
                    "**Honest Limitation #1 — Extreme Out-of-Distribution Snowstorm (2026-03-13):** "
                    "6.31 inches of snow hit SEA (5× the 2023–2025 99th percentile), disrupting 371 of 429 flights (86.5%, 172 cancelled). "
                    "Our model correctly triggered a HIGH alert (151 vs. 79 baseline) AND fired the elevated snow guardrail, "
                    "but underestimated severity by 220 flights because no 2023–2025 training day ever exceeded 262 disruptions."
                )
            elif selected_date == "2026-07-16":
                st.warning(
                    "**Honest Limitation #2 — A Thunderstorm Our Daily Data Couldn't See (2026-07-16):** "
                    "331 departures were disrupted. A thunderstorm led the FAA to stop and then meter SEA traffic, "
                    "but our daily weather data logged ordinary moderate rain (0.25 in, 22.6 mph gusts). "
                    "Our model predicted 129 (NORMAL, 63% risk — below our 72% cutoff). That is why a manager "
                    "checks NWS and FAA status before signing off by 8 PM."
                )

    # ==========================================================================
    # MODE 2: LIVE TOMORROW & INTERACTIVE WHAT-IF SIMULATOR (REAL-TIME MODEL!)
    # ==========================================================================
    else:
        tomorrow = seattle_tomorrow()
        custom_label = f"Custom Scenario ({tomorrow.strftime('%a %b %d, %Y')})"
        defaults = {
            "wi_label": custom_label,
            "wi_sched": 465,
            "wi_lag1": 95,
            "wi_base28": 92,
            "wi_gust": 18,
            "wi_precip": 0.10,
            "wi_snow": 0.0,
            "wi_tmin": 42,
            "wi_tmax": 54,
            "wi_dow": int(tomorrow.weekday()),
            "wi_month": int(tomorrow.month),
            "wi_hol": False,
            "wi_status": "",
        }
        # Streamlit deletes a widget's key whenever the widget is not drawn (e.g. while the
        # Backtest is showing) but keeps plain keys such as wi_label and wi_status. Refilling
        # only the missing keys paired default sliders with the last preset's title, so reset
        # the whole scenario together once the slider keys are gone.
        if "wi_sched" not in st.session_state:
            st.session_state.update(defaults)

        def _apply_preset(label: str, sched: int, lag1: int, base28: int, gust: int, precip: float, snow: float, tmin: int, tmax: int, dow: int, month: int, hol: bool) -> None:
            st.session_state["wi_label"] = label
            st.session_state["wi_sched"] = sched
            st.session_state["wi_lag1"] = lag1
            st.session_state["wi_base28"] = base28
            st.session_state["wi_gust"] = gust
            st.session_state["wi_precip"] = precip
            st.session_state["wi_snow"] = snow
            st.session_state["wi_tmin"] = tmin
            st.session_state["wi_tmax"] = tmax
            st.session_state["wi_dow"] = dow
            st.session_state["wi_month"] = month
            st.session_state["wi_hol"] = hol
            st.session_state["wi_status"] = f"Loaded preset: {label}"

        def _mark_custom() -> None:
            # A hand edit means the inputs no longer match the loaded preset or forecast, so the
            # title becomes a custom name that agrees with the chosen day and month.
            ss = st.session_state
            if (ss["wi_dow"], ss["wi_month"]) == (tomorrow.weekday(), tomorrow.month):
                ss["wi_label"] = custom_label
            else:
                ss["wi_label"] = f"Custom Scenario (a {DAY_NAMES[ss['wi_dow']]} in {MONTH_NAMES[ss['wi_month'] - 1]})"
            ss["wi_status"] = ""

        def _fetch_live_cb() -> None:
            ok, wx, msg = fetch_live_tomorrow_weather()
            st.session_state["wi_status"] = msg
            if ok:
                st.session_state["wi_label"] = f"Live SEA Tomorrow ({wx['date_label']})"
                st.session_state["wi_dow"] = wx["day_of_week"]
                st.session_state["wi_month"] = wx["month"]
                fetched = {
                    "wi_tmin": int(round(wx["temp_min_f"])),
                    "wi_tmax": int(round(wx["temp_max_f"])),
                    "wi_precip": round(float(wx["precip_in"]), 2),
                    "wi_snow": round(float(wx["snow_in"]), 2),
                    "wi_gust": int(round(wx["wind_gust_mph"])),
                }
                # Cap each value to its slider's range (see WI_RANGES) and say so on screen.
                capped = []
                for key, value in fetched.items():
                    lo, hi = WI_RANGES[key]
                    st.session_state[key] = min(max(value, lo), hi)
                    if st.session_state[key] != value:
                        capped.append(f"{key.removeprefix('wi_')} {value} → {st.session_state[key]}")
                if capped:
                    st.session_state["wi_status"] += f" Capped to the slider range: {', '.join(capped)}."

        b1, b2, b3, b4 = st.columns([1.45, 1.0, 1.15, 1.25], vertical_alignment="bottom")
        with b1:
            st.button("🌤️ Fetch Live Tomorrow SEA Weather", width="stretch", type="primary", on_click=_fetch_live_cb)
        with b2:
            st.button(
                "🟢 Calm Winter Tue",
                width="stretch",
                on_click=_apply_preset,
                args=("Calm Winter Tue", 385, 52, 68, 12, 0.05, 0.0, 40, 50, 1, 2, False),
            )
        with b3:
            st.button(
                "🟠 Busy Summer Fri",
                width="stretch",
                on_click=_apply_preset,
                args=("Busy Summer Fri + Carryover", 535, 175, 125, 28, 0.25, 0.0, 56, 78, 4, 7, True),
            )
        with b4:
            st.button(
                "🔴 Winter Storm Shock",
                width="stretch",
                on_click=_apply_preset,
                args=("Severe SEA Snow & Wind Storm", 440, 195, 95, 48, 1.40, 4.0, 26, 33, 4, 1, False),
            )

        if st.session_state.get("wi_status"):
            st.caption(f"ℹ️ {st.session_state['wi_status']}")

        # Compact 2-row live input panel. Every model input is on screen (the high temp used to be
        # hidden state left over from the last preset), and any hand edit calls _mark_custom.
        s1, s2, s3, s4, s5 = st.columns(5, vertical_alignment="top")
        sched = s1.slider("Scheduled SEA Flights", 300, 580, key="wi_sched", step=5, on_change=_mark_custom)
        lag1 = s2.slider("Yesterday Disrupted", 15, 380, key="wi_lag1", step=5, on_change=_mark_custom)
        base28 = s3.slider("4-Week Avg Disrupted", 40, 180, key="wi_base28", step=2, on_change=_mark_custom)
        dow = s4.selectbox("Day of Week", options=list(range(7)), format_func=lambda i: DAY_NAMES[i], key="wi_dow", on_change=_mark_custom)
        month = s5.selectbox("Month", options=list(range(1, 13)), format_func=lambda m: MONTH_NAMES[m - 1], key="wi_month", on_change=_mark_custom)

        w1, w2, w3, w4, w5, w6 = st.columns(6, vertical_alignment="center")
        gust = w1.slider("Max Wind Gust (mph)", *WI_RANGES["wi_gust"], key="wi_gust", step=1, on_change=_mark_custom)
        precip = w2.slider("Daily Rain / Precip (in)", *WI_RANGES["wi_precip"], key="wi_precip", step=0.05, on_change=_mark_custom)
        snow = w3.slider("Daily Snowfall (in)", *WI_RANGES["wi_snow"], key="wi_snow", step=0.1, on_change=_mark_custom)
        tmin = w4.slider("Forecast Low Temp (°F)", *WI_RANGES["wi_tmin"], key="wi_tmin", step=1, on_change=_mark_custom)
        tmax = w5.slider("Forecast High Temp (°F)", *WI_RANGES["wi_tmax"], key="wi_tmax", step=1, on_change=_mark_custom)
        hol = w6.checkbox("Holiday Travel Window (±2d)", key="wi_hol", on_change=_mark_custom)

        live_feat = build_live_feature_row(
            scheduled_flights=sched,
            lag_1_disrupted=lag1,
            roll_28d_mean=float(base28),
            wind_gust_mph=float(gust),
            precip_in=float(precip),
            snow_in=float(snow),
            temp_min_f=float(tmin),
            temp_max_f=float(tmax),  # build_live_feature_row keeps it ≥ low + 4°F
            day_of_week=dow,
            month=month,
            is_holiday_window=hol,
        )
        live_res = score_live_scenario(
            feature_row=live_feat,
            reg_model=reg_model,
            clf_model=clf_model,
            meta=meta,
            date_label=st.session_state["wi_label"],
        )

        render_briefing_body(
            tier=live_res["pred_tier"],
            pred_cnt=live_res["pred_disrupted"],
            base_cnt=float(base28),
            high_prob=live_res["high_risk_prob"],
            cutoff=cutoff,
            val_mae=val_mae,
            sched_flights=sched,
            wind_gust=float(gust),
            precip_in=float(precip),
            snow_in=float(snow),
            brief_text=live_res["executive_brief"],
            feat_row=live_feat,
            shap_row=live_res["shap_series"],
            feature_cols=feature_cols,
            carrier_df=live_res["carrier_df"],
            g_level=live_res["guardrail_level"],
            g_reasons=live_res["guardrail_reasons"],
        )

    st.divider()

    # ==========================================================================
    # EXPANDER 1: HELD-OUT 2026 SCORECARD + WEEK 3 THRESHOLD DIAL & CURVES
    # ==========================================================================
    with st.expander("📊 2026 Held-Out Scorecard & Dollar Threshold Dial (Compared to 4-Week Baseline)"):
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

        # Interactive Week 3 Dollar Cost Dial + Live Curves + Confusion Matrix
        st.markdown("**Interactive Cost Check — Choose the Cutoff in Dollars (Held-Out 2026)**")
        cc1, cc2, cc3 = st.columns(3, vertical_alignment="top")
        c_fn = cc1.number_input("Cost of Missed HIGH Day (FN, $)", min_value=2000, max_value=50000, value=int(meta["cost_fn"]), step=1000)
        c_fp = cc2.number_input("Cost of Standby Call-In (FP/TP, $)", min_value=500, max_value=15000, value=int(meta["cost_fp"]), step=500)
        # Min 0.14 keeps the 0.02 steps on even hundredths, so a dragged dial can land back on 0.72.
        t_dial = cc3.slider("Alert Probability Cutoff (Dial)", 0.14, 0.90, cutoff, 0.02)
        pay_tp = st.checkbox(
            "Count standby shift cost on correct HIGH calls (FP + TP) — matches CFO accounting ($125k/yr headline)",
            value=bool(meta.get("include_tp_cost", True)),
        )

        y_true = (preds["actual_tier"] == "HIGH").astype(int).to_numpy()
        probs_2026 = preds["high_risk_prob"].to_numpy()
        y_pred_dial = (probs_2026 >= t_dial).astype(int)
        tp = int(((y_true == 1) & (y_pred_dial == 1)).sum())
        fn = int(((y_true == 1) & (y_pred_dial == 0)).sum())
        fp = int(((y_true == 0) & (y_pred_dial == 1)).sum())
        tn = int(((y_true == 0) & (y_pred_dial == 0)).sum())
        dial_cost = (fp + (tp if pay_tp else 0)) * c_fp + fn * c_fn

        base_cutoff_flights = int(meta.get("baseline_rule_cutoff", meta["high_threshold_flights"]))
        base_pred = (preds["baseline_4wk"].to_numpy() >= base_cutoff_flights).astype(int)
        b_tp = int(((y_true == 1) & (base_pred == 1)).sum())
        b_fn = int(((y_true == 1) & (base_pred == 0)).sum())
        b_fp = int(((y_true == 0) & (base_pred == 1)).sum())
        base_cost = (b_fp + (b_tp if pay_tp else 0)) * c_fp + b_fn * c_fn
        ann_save = (base_cost - dial_cost) * (365.0 / len(preds))

        m1, m2, m3, m4 = st.columns(4, vertical_alignment="top")
        m1.metric("High-Alert Recall", f"{tp / max(tp + fn, 1):.1%}", f"Caught {tp}/{tp + fn} High days")
        m2.metric("Standby Flag Rate", f"{y_pred_dial.mean():.1%}", f"{fp} standby false alarms")
        m3.metric("2026 Cost (243d)", f"${dial_cost:,.0f}", f"vs. ${base_cost:,.0f} (≥{base_cutoff_flights} rule)")
        m4.metric("Annualized Savings", f"${ann_save:,.0f}/yr", f"vs. 2025-tuned ≥{base_cutoff_flights} rule")

        # Side-by-side Week 3 Curves synced live to t_dial
        ts = np.arange(0.10, 0.95, 0.02)
        precs_c, recs_c, costs_c = [], [], []
        for t in ts:
            yp = (probs_2026 >= t).astype(int)
            _tp = int(((y_true == 1) & (yp == 1)).sum())
            _fp = int(((y_true == 0) & (yp == 1)).sum())
            _fn = int(((y_true == 1) & (yp == 0)).sum())
            precs_c.append(_tp / max(_tp + _fp, 1))
            recs_c.append(_tp / max(_tp + _fn, 1))
            costs_c.append(((_fp + (_tp if pay_tp else 0)) * c_fp + _fn * c_fn) / 1000.0)

        w3_a, w3_b = st.columns(2, vertical_alignment="top")
        with w3_a:
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(x=ts, y=precs_c, name="Precision", line=dict(color="#0F2744", width=2.2)))
            fig_pr.add_trace(go.Scatter(x=ts, y=recs_c, name="Recall", line=dict(color="#0D9488", width=2.2)))
            fig_pr.add_vline(x=t_dial, line_dash="dash", line_color="#DC2626", annotation_text=f"Dial: {t_dial:.2f}")
            fig_pr.update_layout(
                height=285,
                margin=dict(l=10, r=10, t=65, b=20),
                title=dict(text="Precision & Recall vs. Threshold", y=0.95),
                xaxis_title="Decision Threshold",
                yaxis_title="Score (0–1)",
                yaxis=dict(range=[0, 1.05]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_pr, width="stretch")
        with w3_b:
            fig_cost = go.Figure()
            fig_cost.add_trace(go.Scatter(x=ts, y=costs_c, name="Model 243d Cost ($K)", line=dict(color="#0F2744", width=2.4)))
            fig_cost.add_hline(y=base_cost / 1000.0, line_dash="dot", line_color="#D97706", annotation_text=f"Tuned ≥{base_cutoff_flights} (${base_cost/1000:.0f}K)", annotation_position="top left")
            fig_cost.add_vline(x=t_dial, line_dash="dash", line_color="#DC2626", annotation_text=f"${dial_cost/1000:.1f}K")
            fig_cost.update_layout(
                height=285,
                margin=dict(l=10, r=10, t=65, b=20),
                title=dict(text="Expected 243-Day Staffing Cost ($K)", y=0.95),
                xaxis_title="Decision Threshold",
                yaxis_title="Cost ($ Thousands)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_cost, width="stretch")

        cm_df = pd.DataFrame(
            [
                {"Actual \\ Predicted": "Actual Normal / Low (0)", "Pred Normal (0)": f"TN = {tn}", "Pred HIGH (1)": f"FP = {fp} (${fp * c_fp:,.0f})"},
                {"Actual \\ Predicted": "Actual HIGH ≥150 (1)", "Pred Normal (0)": f"FN = {fn} (${fn * c_fn:,.0f})", "Pred HIGH (1)": f"TP = {tp} (${tp * c_fp:,.0f} standby)" if pay_tp else f"TP = {tp} (Caught)"},
            ]
        )
        st.dataframe(cm_df, hide_index=True, width="stretch")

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
            height=290,
            margin=dict(l=10, r=10, t=25, b=20),
            yaxis_title="Disrupted Departures / Day",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_tl, width="stretch")

    # ==========================================================================
    # EXPANDER 2: FAILURE MODES, LEAKAGE STRESS TEST, RESIDUALS & DRIFT
    # ==========================================================================
    with st.expander("🛡️ Failure Modes, Weather-Leakage Proof, Residual Audit & Drift (PSI)"):
        f1, f2 = st.columns(2, vertical_alignment="top")
        with f1:
            st.markdown("**Residual Outlier Plot (2026 Held-Out Test)**")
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
                height=270,
                margin=dict(l=12, r=12, t=12, b=36),
                xaxis_title="Predicted Disrupted Flights",
                yaxis_title="Residual (Actual − Predicted)",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_res, width="stretch")

        with f2:
            st.markdown("**Global Driver Audit (Mean |SHAP| Across 2026)**")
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
                height=270,
                margin=dict(l=12, r=20, t=12, b=36),
                xaxis_title="Avg |Impact| (Disrupted Flights)",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_glob, width="stretch")

        st.markdown("**Automated Anti-Leakage Audit, 24-Hr Weather & 6:00 PM `lag_1` Stress Tests (`src/leakage_audit.py`)**")
        if data["leak_audit_meta"] is not None:
            lm = data["leak_audit_meta"]
            st.success(
                f"✅ **Anti-Leakage Audit: {lm['checks_passed']}/{lm['checks_total']} Automated Checks Passed** — "
                "Perturbation lag isolation (`.shift(1)` proven bit-for-bit), zero post-hoc target columns, "
                "strict chronological `2023–2024 / 2025 / 2026` splits, 24-hr weather forecast-noise, "
                "and 6:00 PM intraday `lag_1` cutoff robustness."
            )
        if data["leak_audit_df"] is not None:
            leak_df = data["leak_audit_df"][["scenario", "mae_display", "pr_auc", "recall", "takeaway"]].rename(
                columns={
                    "scenario": "2026 Test Scenario",
                    "mae_display": "2026 MAE",
                    "pr_auc": "PR-AUC",
                    "recall": "Recall",
                    "takeaway": "Takeaway",
                }
            )
            leak_df["PR-AUC"] = leak_df["PR-AUC"].map(lambda x: f"{x:.3f}")
            leak_df["Recall"] = leak_df["Recall"].map(lambda x: f"{x * 100:.1f}%")
        else:
            leak_df = pd.DataFrame([
                {"2026 Test Scenario": "Run `python -m src.leakage_audit` to generate artifacts/leakage_audit.csv", "2026 MAE": "—", "PR-AUC": "—", "Recall": "—", "Takeaway": "Missing audit artifact"}
            ])
        st.dataframe(leak_df, hide_index=True, width="stretch")

        st.markdown("**Top 10 Worst 2026 Misses (For Role 3 Failure Audit)**")
        st.dataframe(
            data["worst"][["Date", "actual_disrupted", "pred_disrupted", "baseline_4wk", "actual_tier", "pred_tier", "wind_gust_mph", "precip_in"]].head(10),
            hide_index=True,
            width="stretch",
        )

        st.markdown(
            f"""
            **Drift Check (2023–2025 vs. 2026):** Median disrupted departures rose from
            **{meta['train_median_disrupted']:.1f} → {meta['test_median_disrupted']:.1f} (+{(meta['test_median_disrupted']/meta['train_median_disrupted']-1)*100:.0f}%)**.
            Input PSI scores: `{meta['psi_2026_vs_train']}`.
            """
        )


if __name__ == "__main__":
    main()
