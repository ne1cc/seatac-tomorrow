"""
Deterministic SHAP-to-English operational briefing formatter (Week 4 + Week 6).

Intent:
    Translate local SHAP feature attributions and actual feature values into a
    single plain-English executive sentence for SEA 6:00 PM operations managers,
    avoiding un-evaluated LLM prose ("Use the Least Autonomy That Works").

Contract:
    - format_feature_value() formats a raw feature value into human-friendly ops text.
    - build_executive_brief() returns a 1-sentence string naming the top 2–3 SHAP
      drivers with actual values and direction (in predicted flights).
    - evaluate_guardrails() returns (level, messages) flagging out-of-training-range
      inputs or borderline High-alert probability near the decision cutoff.

Limits:
    - Assumes SHAP values come from the regression model (units = disrupted flights)
      so positive/negative contributions map directly to flight counts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data import FEATURE_LABELS

TIER_ACTIONS = {
    "LOW": "Standard lean shift — hold discretionary overtime.",
    "NORMAL": "Standard baseline roster — monitor morning departure bank.",
    "HIGH": "Activate standby gate, ramp, and rebooking crew for 05:30–10:00 morning bank.",
}


def format_feature_value(feature: str, value: float) -> str:
    """Format a single evening-before feature value into plain operational units."""
    if feature in {"scheduled_flights", "lag_1_disrupted", "lag_2_disrupted", "lag_7_disrupted", "roll_7d_max"}:
        return f"{int(round(value))} flights"
    if feature in {"roll_7d_mean", "roll_28d_mean", "same_dow_4wk_mean", "roll_7d_std"}:
        return f"{value:.0f} flights"
    if feature == "flights_vs_28d_avg":
        return f"{value:+.0f} vs 4-wk avg"
    if feature in {"alaska_share", "delta_share", "skywest_share", "lag_1_rate"}:
        return f"{value * 100:.0f}%"
    if feature in {"temp_max_f", "temp_min_f"}:
        return f"{value:.0f}°F"
    if feature in {"wind_max_mph", "wind_gust_mph"}:
        return f"{value:.0f} mph"
    if feature in {"precip_in", "snow_in"}:
        return f"{value:.2f} in"
    if feature in {"is_freezing", "is_storm_code", "is_weekend", "is_us_holiday", "is_holiday_window"}:
        return "Yes" if value >= 0.5 else "No"
    if feature == "day_of_week":
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        idx = int(round(value)) % 7
        return days[idx]
    return f"{value:.2f}"


def top_shap_drivers(
    feature_row: pd.Series | dict[str, float],
    shap_values: np.ndarray,
    feature_cols: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """
    Rank features by absolute SHAP flight impact and attach human-readable labels.

    Contract:
        - Returns list of top_k dicts sorted descending by |shap_flights|.
    """
    pairs = []
    for feat, sv in zip(feature_cols, shap_values):
        raw_val = float(feature_row[feat])
        pairs.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "raw_value": raw_val,
            "value_str": format_feature_value(feat, raw_val),
            "shap_flights": float(sv),
        })
    pairs.sort(key=lambda d: abs(d["shap_flights"]), reverse=True)
    return pairs[:top_k]


def build_executive_brief(
    date_label: str,
    alert_tier: str,
    pred_disrupted: float,
    baseline_28d: float,
    drivers: list[dict[str, Any]],
) -> str:
    """
    Generate a grounded 1-sentence executive briefing naming the top 3 SHAP drivers.

    Contract:
        - Never invents numbers or causes outside the supplied drivers list.
        - Names top 3 features with actual values and signed flight contribution.
    """
    # 1. Format top 3 drivers with their actual observed/evening-before values and direction
    parts = []
    for d in drivers[:3]:
        sign = "+" if d["shap_flights"] >= 0 else ""
        # Strip trailing unit parentheticals like "(in)" or "(mph)" already present in value_str
        clean_lbl = d["label"].split(" (")[0]
        clean_lbl = clean_lbl[0].lower() + clean_lbl[1:] if not clean_lbl.startswith(("SEA", "US", "Alaska", "Delta", "SkyWest")) else clean_lbl
        parts.append(f"{clean_lbl} ({d['value_str']}, {sign}{d['shap_flights']:.0f} flights)")

    if len(parts) == 3:
        driver_phrase = f"{parts[0]}, {parts[1]}, and {parts[2]}"
    else:
        driver_phrase = ", ".join(parts)

    # 2. Anchor predicted count against the 4-week rolling baseline ("Compared to what?")
    delta_vs_base = pred_disrupted - baseline_28d
    rel_phrase = (
        f"{abs(delta_vs_base):.0f} above"
        if delta_vs_base >= 2
        else (f"{abs(delta_vs_base):.0f} below" if delta_vs_base <= -2 else "in line with")
    )

    return (
        f"{alert_tier} alert for {date_label} (~{pred_disrupted:.0f} disrupted flights, "
        f"{rel_phrase} the 4-week avg of {baseline_28d:.0f}): "
        f"main drivers are {driver_phrase}."
    )


def evaluate_guardrails(
    feature_row: pd.Series | dict[str, float],
    high_prob: float,
    high_threshold_prob: float,
    train_p99: dict[str, float],
) -> tuple[str, list[str]]:
    """
    Check Week 6 Human-in-the-Loop guardrail conditions for a single evening forecast.

    Contract:
        - Returns ("ESCALATE", reasons) when any key input exceeds 2023–2025 99th percentile
          or High-risk probability sits within ±0.05 of the alert cutoff.
        - Returns ("STANDARD", []) otherwise.
    """
    reasons: list[str] = []

    # 1. Out-of-distribution input check against 2023–2025 training 99th percentiles
    monitored = [
        ("wind_gust_mph", "wind gusts"),
        ("snow_in", "snowfall"),
        ("precip_in", "precipitation"),
        ("scheduled_flights", "scheduled departures"),
        ("lag_1_disrupted", "yesterday's disruptions"),
    ]
    for col, nice_name in monitored:
        if col in train_p99 and float(feature_row[col]) > train_p99[col] and train_p99[col] > 0:
            reasons.append(
                f"{nice_name} ({format_feature_value(col, float(feature_row[col]))}) "
                f"exceeds 2023–2025 training 99th pct ({format_feature_value(col, train_p99[col])})"
            )

    # 2. Borderline probability check near the cost-tuned High-alert cutoff
    if abs(high_prob - high_threshold_prob) <= 0.05:
        reasons.append(
            f"High-risk score ({high_prob * 100:.0f}%) sits within ±5% of the "
            f"{high_threshold_prob * 100:.0f}% alert cutoff"
        )

    return ("ESCALATE", reasons) if reasons else ("STANDARD", [])
