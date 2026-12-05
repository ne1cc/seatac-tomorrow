"""
Live tomorrow SEA weather fetch and real-time What-If inference engine.

Intent:
    Allow Demo Day judges and SEA station managers to run the frozen Ridge +
    LogisticRegression models live on either tonight's real Open-Meteo forecast
    for tomorrow or any custom What-If schedule/weather scenario (<50ms).

Contract:
    - fetch_live_tomorrow_weather() returns (ok, weather_dict, status_msg); never raises
      so offline Demo Day runs degrade gracefully.
    - score_live_scenario() returns a unified briefing payload (pred_disrupted,
      high_risk_prob, pred_tier, shap_values, drivers, executive_brief, guardrail_level,
      guardrail_reasons, carrier_estimates) matching the held-out 2026 UI contract.

Limits:
    - Exact linear SHAP uses StandardScaler + RidgeCV coefficients (verified 0.0 diff
      against saved 2026 attributions); requires reg_model to be a sklearn Pipeline
      with ("scaler", "model") steps.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import requests

from src.brief import build_executive_brief, evaluate_guardrails, top_shap_drivers
from src.data import (
    AIRLINE_NAMES,
    FEATURE_COLS,
    OPEN_METEO_FORECAST_URL,
    SEA_LAT,
    SEA_LON,
    WEATHER_DAILY_VARS,
)

# Typical SEA 2026 carrier shares (used for What-If airline exposure breakdown)
DEFAULT_CARRIER_SHARES = {
    "AS": 0.470,
    "DL": 0.198,
    "OO": 0.165,
    "UA": 0.055,
    "WN": 0.050,
    "AA": 0.037,
    "OTHER": 0.025,
}

# Concrete operational staffing guidance aligned with Role 2's Cost Sheet
TIER_HEADCOUNT = {
    "LOW": "Trim 2–3 discretionary overtime slots; run lean morning desk.",
    "NORMAL": "Run standard baseline roster (0 extra standby call-ins).",
    "HIGH": "Call in +6 standby crew (4 gate/rebooking agents + 2 ramp leads) for 05:30–10:00 bank.",
}

try:
    SEA_TZ = ZoneInfo("America/Los_Angeles")
except ZoneInfoNotFoundError:
    # shortcut: a host with no time-zone database falls back to fixed PST, an hour off in summer.
    SEA_TZ = timezone(timedelta(hours=-8))


def seattle_tomorrow(now: datetime | None = None) -> date:
    """
    Return tomorrow's date on the Seattle calendar, whatever zone the server clock uses.

    Contract:
        - `now` is an optional timezone-aware moment (tests pass a fixed UTC time);
          it defaults to the current time.

    Limits:
        - Hosted servers usually run in UTC, where date.today() turns over at 4 PM
          Pacific (5 PM in summer); that is why this does not use date.today().
    """
    now = now or datetime.now(SEA_TZ)
    return now.astimezone(SEA_TZ).date() + timedelta(days=1)


def fetch_live_tomorrow_weather(timeout: int = 8) -> tuple[bool, dict[str, Any], str]:
    """
    Fetch tomorrow's real SEA daily weather forecast from Open-Meteo (free, keyless).

    Contract:
        - Returns (True, weather_dict, status_msg) on HTTP 200.
        - Returns (False, {}, error_msg) if offline or API fails; never raises.
    """
    params = {
        "latitude": SEA_LAT,
        "longitude": SEA_LON,
        "daily": ",".join(WEATHER_DAILY_VARS),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": "America/Los_Angeles",
        "forecast_days": 2,
    }
    try:
        resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        daily = resp.json()["daily"]
        # Index 1 is tomorrow (index 0 is today)
        idx = 1 if len(daily["time"]) > 1 else 0
        t_date = pd.Timestamp(daily["time"][idx])
        weather = {
            "date_str": str(t_date.date()),
            "date_label": t_date.strftime("%a %b %d, %Y"),
            "day_of_week": int(t_date.day_of_week),
            "month": int(t_date.month),
            "temp_max_f": float(daily["temperature_2m_max"][idx]),
            "temp_min_f": float(daily["temperature_2m_min"][idx]),
            "precip_in": float(daily["precipitation_sum"][idx]),
            "snow_in": float(daily["snowfall_sum"][idx]),
            "wind_max_mph": float(daily["wind_speed_10m_max"][idx]),
            "wind_gust_mph": float(daily["wind_gusts_10m_max"][idx]),
            "weather_code": int(daily["weather_code"][idx]),
        }
        return True, weather, f"Loaded live Open-Meteo SEA forecast for {weather['date_label']}."
    except Exception as exc:
        tomorrow = seattle_tomorrow()
        return (
            False,
            {},
            f"Offline or Open-Meteo unavailable ({type(exc).__name__}). Adjust sliders manually for {tomorrow.strftime('%a %b %d, %Y')}.",
        )


def build_live_feature_row(
    scheduled_flights: int,
    lag_1_disrupted: int,
    roll_28d_mean: float,
    wind_gust_mph: float,
    precip_in: float,
    snow_in: float,
    temp_min_f: float,
    temp_max_f: float,
    day_of_week: int,
    month: int,
    is_holiday_window: bool,
    base_28d_flights: float = 455.0,
) -> pd.Series:
    """
    Construct a complete 28-feature evening-before row from interactive ops controls.

    Contract:
        - Returns pd.Series indexed by FEATURE_COLS with zero NaNs.
        - Derives correlated rolling momentum features consistently from lag_1 and roll_28d_mean.
    """
    prev_flights = max(scheduled_flights, 200)
    lag_1_rate = float(np.clip(lag_1_disrupted / prev_flights, 0.0, 1.0))
    # Smooth 7-day momentum blends yesterday's carryover with recent 4-week baseline
    roll_7d_mean = 0.45 * lag_1_disrupted + 0.55 * roll_28d_mean
    roll_7d_max = max(float(lag_1_disrupted), roll_28d_mean * 1.35)
    roll_7d_std = max(abs(lag_1_disrupted - roll_28d_mean) * 0.45, 18.0)
    wind_max_mph = round(wind_gust_mph * 0.62, 1)
    is_storm = int(precip_in >= 0.15 or snow_in > 0.0 or wind_gust_mph >= 30.0)

    row = {
        "scheduled_flights": float(scheduled_flights),
        "flights_vs_28d_avg": float(scheduled_flights - base_28d_flights),
        "alaska_share": DEFAULT_CARRIER_SHARES["AS"],
        "delta_share": DEFAULT_CARRIER_SHARES["DL"],
        "skywest_share": DEFAULT_CARRIER_SHARES["OO"],
        "day_of_week": float(day_of_week),
        "is_weekend": float(1 if day_of_week in (5, 6) else 0),
        "month_sin": float(np.sin(2 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * month / 12.0)),
        "is_us_holiday": float(1 if is_holiday_window else 0),
        "is_holiday_window": float(1 if is_holiday_window else 0),
        "lag_1_disrupted": float(lag_1_disrupted),
        "lag_2_disrupted": float(0.6 * lag_1_disrupted + 0.4 * roll_28d_mean),
        "lag_7_disrupted": float(roll_28d_mean),
        "lag_1_rate": lag_1_rate,
        "roll_7d_mean": float(roll_7d_mean),
        "roll_7d_max": float(roll_7d_max),
        "roll_7d_std": float(roll_7d_std),
        "roll_28d_mean": float(roll_28d_mean),
        "same_dow_4wk_mean": float(roll_28d_mean),
        "temp_max_f": float(max(temp_max_f, temp_min_f + 4.0)),
        "temp_min_f": float(temp_min_f),
        "is_freezing": float(1 if temp_min_f <= 32.0 else 0),
        "precip_in": float(precip_in),
        "snow_in": float(snow_in),
        "wind_max_mph": float(wind_max_mph),
        "wind_gust_mph": float(wind_gust_mph),
        "is_storm_code": float(is_storm),
    }
    return pd.Series(row)[FEATURE_COLS]


def score_live_scenario(
    feature_row: pd.Series,
    reg_model: Any,
    clf_model: Any,
    meta: dict[str, Any],
    date_label: str,
) -> dict[str, Any]:
    """
    Score a custom or live tomorrow scenario using the frozen Ridge + Logistic models.

    Contract:
        - Runs live predict() & predict_proba() + exact standardized linear SHAP.
        - Applies identical alert tier rules, 1-sentence brief, and Confirm First guardrails
          used on the held-out 2026 evaluation.
    """
    fcols = meta["feature_cols"]
    X_one = pd.DataFrame([feature_row[fcols].to_dict()])

    # 1. Live point prediction & High-alert probability
    pred_count = float(np.clip(reg_model.predict(X_one)[0], 0, None))
    high_prob = float(clf_model.predict_proba(X_one)[0, 1])

    # 2. Exact linear SHAP contributions (units = disrupted flights vs. training average)
    scaler = reg_model.named_steps["scaler"]
    ridge = reg_model.named_steps["model"]
    x_sc = scaler.transform(X_one)[0]
    # Note: scaler centered X_train to mean 0, so (x_sc - 0) * coef_ equals exact linear SHAP
    shap_vals = x_sc * ridge.coef_

    # 3. Alert tier, deterministic executive brief, and Week 6 guardrail check
    cutoff = float(meta["chosen_high_prob_cutoff"])
    high_thr = float(meta["high_threshold_flights"])
    low_thr = float(meta["low_threshold_flights"])

    if high_prob >= cutoff or pred_count >= high_thr:
        pred_tier = "HIGH"
    elif pred_count < low_thr:
        pred_tier = "LOW"
    else:
        pred_tier = "NORMAL"

    drivers = top_shap_drivers(feature_row, shap_vals, fcols, top_k=5)
    brief = build_executive_brief(
        date_label=date_label,
        alert_tier=pred_tier,
        pred_disrupted=pred_count,
        baseline_28d=float(feature_row["roll_28d_mean"]),
        drivers=drivers,
    )
    g_level, g_reasons = evaluate_guardrails(feature_row, high_prob, cutoff, meta["train_p99"])

    # 4. Proportional carrier disruption estimate for station staffing visibility
    sched_total = int(round(float(feature_row["scheduled_flights"])))
    carrier_rows = []
    for code, share in DEFAULT_CARRIER_SHARES.items():
        c_flights = int(round(sched_total * share))
        carrier_rows.append({
            "Airline": AIRLINE_NAMES.get(code, "Other Airlines"),
            "Scheduled Flights": c_flights,
            "Share of SEA": f"{share * 100:.1f}%",
            "Est. Disrupted": int(round(pred_count * share)),
        })

    return {
        "pred_disrupted": round(pred_count, 1),
        "high_risk_prob": high_prob,
        "pred_tier": pred_tier,
        "shap_series": pd.Series(shap_vals, index=fcols),
        "drivers": drivers,
        "executive_brief": brief,
        "guardrail_level": g_level,
        "guardrail_reasons": " | ".join(g_reasons),
        "carrier_df": pd.DataFrame(carrier_rows),
    }
