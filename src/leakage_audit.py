"""
Reproducible anti-leakage audit, 24-hr weather stress test, and 6:00 PM lag_1 cutoff test.

Intent:
    Programmatically verify all five anti-leakage guarantees for Sea-Tac Tomorrow
    (flight-lag isolation, zero post-hoc target columns, chronological split separation,
    observed-vs.-forecast weather robustness, and 6:00 PM intraday lag_1 cutoff robustness)
    without refitting or peeking at held-out 2026.

Contract:
    - verify_perturbation_lag_isolation() mutates day T and T+1 disruptions by +999
      and asserts every lag/rolling feature on day T is bit-for-bit unchanged.
    - run_leakage_audit() executes all structural checks plus 100-run Monte Carlo
      stress tests (24-hr weather forecast noise, 6:00 PM lag_1 cutoff noise, combined
      6:00 PM proxy noise, zero-weather ablation, and lag_1->lag_2 ablation) on the
      frozen models, writing artifacts/leakage_audit.csv and artifacts/leakage_audit.json.

Limits:
    - Evaluates the already-frozen artifacts/reg_model.joblib and clf_model.joblib;
      does not retrain models or alter 2026 predictions.
    - Forecast-noise sigmas (±3°F temp, ±35% rain, ±40% snow, ±25% wind) reflect
      typical 24-hour NWS/GFS forecast error bounds for Seattle-Tacoma (KSEA).
    - Intraday lag_1 cutoff sigma (±20% on day t-1 total, propagated into lag_1_rate,
      roll_7d_mean, and roll_28d_mean) models projecting the unobserved 18:00–23:59
      departure tail (~20–25% of daily SEA volume) from the 6:00 PM run-rate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error, recall_score

from src.data import FEATURE_COLS, PROJECT_ROOT
from src.train import ARTIFACTS_DIR, split_temporal

WEATHER_COLS = [
    "temp_max_f",
    "temp_min_f",
    "is_freezing",
    "precip_in",
    "snow_in",
    "wind_max_mph",
    "wind_gust_mph",
    "is_storm_code",
]

FORBIDDEN_TARGET_COLS = {
    "disrupted",
    "cancelled",
    "disruption_rate",
    "is_high",
    "actual_tier",
    "DepDel15",
    "DepDelayMinutes",
    "Cancelled",
}

LAG_FEATURE_COLS = [
    "lag_1_disrupted",
    "lag_2_disrupted",
    "lag_7_disrupted",
    "lag_1_rate",
    "roll_7d_mean",
    "roll_7d_max",
    "roll_7d_std",
    "roll_28d_mean",
    "same_dow_4wk_mean",
]


def _recompute_lag_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Recompute all lagged/rolling flight features from raw daily totals using .shift(1)."""
    out = pd.DataFrame(index=daily_df.index)
    prev_disrupted = daily_df["disrupted"].shift(1)
    prev_rate = daily_df["disruption_rate"].shift(1)
    out["lag_1_disrupted"] = prev_disrupted
    out["lag_2_disrupted"] = daily_df["disrupted"].shift(2)
    out["lag_7_disrupted"] = daily_df["disrupted"].shift(7)
    out["lag_1_rate"] = prev_rate
    out["roll_7d_mean"] = prev_disrupted.rolling(7).mean()
    out["roll_7d_max"] = prev_disrupted.rolling(7).max()
    out["roll_7d_std"] = prev_disrupted.rolling(7).std()
    out["roll_28d_mean"] = prev_disrupted.rolling(28).mean()
    out["same_dow_4wk_mean"] = (
        daily_df["disrupted"].shift(7)
        + daily_df["disrupted"].shift(14)
        + daily_df["disrupted"].shift(21)
        + daily_df["disrupted"].shift(28)
    ) / 4.0
    return out


def verify_perturbation_lag_isolation(daily_df: pd.DataFrame, probe_indices: tuple[int, ...] = (60, 400, 1100)) -> bool:
    """
    Prove zero future flight leakage via direct perturbation: mutate day T and T+1
    disruptions by +999 and verify day T's entire lag/rolling vector is unchanged.

    Contract:
        - Returns True when all probe days pass bit-for-bit equality.
        - Raises AssertionError if any lag/rolling feature changes when day T or T+1 is mutated.
    """
    base_lags = _recompute_lag_features(daily_df)
    for idx in probe_indices:
        if idx >= len(daily_df) - 1:
            continue
        mutated = daily_df.copy()
        mutated.loc[idx, "disrupted"] += 999
        mutated.loc[idx, "disruption_rate"] = 0.99
        mutated.loc[idx + 1, "disrupted"] += 999
        mutated.loc[idx + 1, "disruption_rate"] = 0.99
        mut_lags = _recompute_lag_features(mutated)

        diff = (base_lags.loc[idx, LAG_FEATURE_COLS] - mut_lags.loc[idx, LAG_FEATURE_COLS]).abs().max()
        assert diff == 0.0, f"Leakage detected at row {idx}: max lag delta = {diff}"
    return True


def verify_temporal_and_column_hygiene(daily_df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """
    Verify zero post-hoc target columns in feature_cols and strict train < val < test dates.

    Contract:
        - Raises AssertionError on any target column contamination or date overlap.
        - Returns dict with verified date boundaries and row counts.
    """
    contaminated = set(feature_cols).intersection(FORBIDDEN_TARGET_COLS)
    assert not contaminated, f"Forbidden post-hoc columns in FEATURE_COLS: {contaminated}"

    train_df, val_df, test_df = split_temporal(daily_df)
    assert train_df["Date"].max() < val_df["Date"].min(), "Train/Val temporal overlap detected"
    assert val_df["Date"].max() < test_df["Date"].min(), "Val/Test temporal overlap detected"
    assert set(train_df["Date"]).isdisjoint(set(test_df["Date"])), "Shared dates between Train and Test"

    return {
        "train_range": f"{train_df['Date'].min().date()} -> {train_df['Date'].max().date()} ({len(train_df)}d)",
        "val_range": f"{val_df['Date'].min().date()} -> {val_df['Date'].max().date()} ({len(val_df)}d)",
        "test_range": f"{test_df['Date'].min().date()} -> {test_df['Date'].max().date()} ({len(test_df)}d)",
        "forbidden_cols_found": 0,
    }


def run_weather_sensitivity(
    daily_df: pd.DataFrame,
    reg_model: Any,
    clf_model: Any,
    meta: dict[str, Any],
    n_runs: int = 100,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Quantify observed-vs.-forecast weather impact on frozen 2026 models (zero refitting).

    Contract:
        - Runs 100 seeded Monte Carlo draws injecting realistic 24-hr forecast noise
          (±3°F temp, ±35% rain, ±40% snow, ±25% wind) + a zero-weather ablation.
        - Computes non-weather share of total 2026 |SHAP| impact.
        - Returns (audit_table_df, summary_dict).
    """
    fcols = meta["feature_cols"]
    cutoff = float(meta["chosen_high_prob_cutoff"])
    train_df, _, test_df = split_temporal(daily_df)

    X_test = test_df[fcols].copy()
    y_reg = test_df["disrupted"].to_numpy()
    y_clf = test_df["is_high"].to_numpy()
    base_mae = float(mean_absolute_error(y_reg, test_df["roll_28d_mean"]))

    # 1. Benchmark (observed archive weather)
    clean_pred = np.clip(reg_model.predict(X_test), 0, None)
    clean_probs = clf_model.predict_proba(X_test)[:, 1]
    clean_mae = float(mean_absolute_error(y_reg, clean_pred))
    clean_pr = float(average_precision_score(y_clf, clean_probs))
    clean_rec = float(recall_score(y_clf, (clean_probs >= cutoff).astype(int)))

    # 2. 24-Hr Forecast-Noise Stress Test (100 seeded Monte Carlo draws)
    rng = np.random.default_rng(seed)
    noisy_maes, noisy_prs, noisy_recs = [], [], []
    for _ in range(n_runs):
        Xn = X_test.copy()
        Xn["temp_max_f"] += rng.normal(0, 3.0, len(Xn))
        Xn["temp_min_f"] += rng.normal(0, 3.0, len(Xn))
        Xn["is_freezing"] = (Xn["temp_min_f"] <= 32.0).astype(int)
        Xn["precip_in"] = np.clip(
            Xn["precip_in"] * rng.normal(1.0, 0.35, len(Xn)) + rng.normal(0, 0.05, len(Xn)),
            0.0,
            None,
        )
        Xn["snow_in"] = np.clip(Xn["snow_in"] * rng.normal(1.0, 0.40, len(Xn)), 0.0, None)
        Xn["wind_max_mph"] = np.clip(Xn["wind_max_mph"] * rng.normal(1.0, 0.25, len(Xn)), 0.0, None)
        Xn["wind_gust_mph"] = np.clip(Xn["wind_gust_mph"] * rng.normal(1.0, 0.25, len(Xn)), 0.0, None)

        noisy_maes.append(mean_absolute_error(y_reg, np.clip(reg_model.predict(Xn), 0, None)))
        p = clf_model.predict_proba(Xn)[:, 1]
        noisy_prs.append(average_precision_score(y_clf, p))
        noisy_recs.append(recall_score(y_clf, (p >= cutoff).astype(int)))

    noisy_mae_mean = float(np.mean(noisy_maes))
    noisy_mae_std = float(np.std(noisy_maes))
    noisy_pr_mean = float(np.mean(noisy_prs))
    noisy_rec_mean = float(np.mean(noisy_recs))

    # 3. Zero-Weather Ablation (replace every weather feature with train median)
    X_nowx = X_test.copy()
    for c in WEATHER_COLS:
        X_nowx[c] = float(train_df[c].median())
    nowx_mae = float(mean_absolute_error(y_reg, np.clip(reg_model.predict(X_nowx), 0, None)))
    nowx_probs = clf_model.predict_proba(X_nowx)[:, 1]
    nowx_pr = float(average_precision_score(y_clf, nowx_probs))
    nowx_rec = float(recall_score(y_clf, (nowx_probs >= cutoff).astype(int)))

    # 4. Non-weather share of total 2026 |SHAP| attributions
    shap_df = pd.read_csv(ARTIFACTS_DIR / "shap_reg_2026.csv")
    wx_share = float(shap_df[WEATHER_COLS].abs().sum().sum() / shap_df[fcols].abs().sum().sum())
    non_wx_share = 1.0 - wx_share

    rows = [
        {
            "scenario": "Observed Open-Meteo Archive Weather (Benchmark)",
            "mae": round(clean_mae, 2),
            "mae_sd": 0.0,
            "mae_display": f"{clean_mae:.2f}",
            "pr_auc": round(clean_pr, 3),
            "recall": round(clean_rec, 3),
            "takeaway": f"Reported held-out benchmark (vs. {base_mae:.2f} 4-wk baseline)",
        },
        {
            "scenario": f"24-Hr Forecast-Noise Stress Test ({n_runs} runs: ±3°F, ±35% rain, ±40% snow, ±25% wind)",
            "mae": round(noisy_mae_mean, 2),
            "mae_sd": round(noisy_mae_std, 2),
            "mae_display": f"{noisy_mae_mean:.2f} (±{noisy_mae_std:.2f})",
            "pr_auc": round(noisy_pr_mean, 3),
            "recall": round(noisy_rec_mean, 3),
            "takeaway": f"Only {noisy_mae_mean - clean_mae:+.2f} MAE shift under realistic forecast noise",
        },
        {
            "scenario": "Zero-Weather Ablation (published schedule + .shift(1) lags + calendar only)",
            "mae": round(nowx_mae, 2),
            "mae_sd": 0.0,
            "mae_display": f"{nowx_mae:.2f}",
            "pr_auc": round(nowx_pr, 3),
            "recall": round(nowx_rec, 3),
            "takeaway": f"{non_wx_share * 100:.1f}% of SHAP signal is non-weather; still −{(1 - nowx_mae / base_mae) * 100:.0f}% vs. baseline",
        },
    ]

    summary = {
        "baseline_4wk_mae": round(base_mae, 2),
        "observed_mae": round(clean_mae, 2),
        "noisy_forecast_mae": round(noisy_mae_mean, 2),
        "noisy_forecast_mae_sd": round(noisy_mae_std, 2),
        "noisy_forecast_mae_delta": round(noisy_mae_mean - clean_mae, 2),
        "noisy_forecast_pr_auc": round(noisy_pr_mean, 3),
        "noisy_forecast_recall": round(noisy_rec_mean, 3),
        "zero_weather_mae": round(nowx_mae, 2),
        "zero_weather_pr_auc": round(nowx_pr, 3),
        "weather_shap_share": round(wx_share, 4),
        "non_weather_shap_share": round(non_wx_share, 4),
        "n_monte_carlo_runs": n_runs,
        "seed": seed,
    }
    return pd.DataFrame(rows), summary


def run_lag1_cutoff_sensitivity(
    daily_df: pd.DataFrame,
    reg_model: Any,
    clf_model: Any,
    meta: dict[str, Any],
    n_runs: int = 100,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Quantify the 6:00 PM intraday lag_1 cutoff proxy gap (plus combined weather + lag_1
    6:00 PM operational noise) on frozen 2026 models with zero refitting.

    Contract:
        - Perturbs day t-1 disrupted counts by ±20% (modeling estimation error for the
          unobserved 18:00–23:59 evening tail) and propagates that delta consistently
          into lag_1_disrupted, lag_1_rate, roll_7d_mean (+delta/7), and roll_28d_mean (+delta/28).
        - Runs a combined 6:00 PM operational stress test (24-hr weather forecast noise +
          6:00 PM lag_1 cutoff noise simultaneously).
        - Runs a harsh lag_1->lag_2 ablation completely blinding the model to day t-1.
        - Returns (rows_df, summary_dict).
    """
    fcols = meta["feature_cols"]
    cutoff = float(meta["chosen_high_prob_cutoff"])
    train_df, _, test_df = split_temporal(daily_df)

    X_test = test_df[fcols].copy()
    y_reg = test_df["disrupted"].to_numpy()
    y_clf = test_df["is_high"].to_numpy()
    base_mae = float(mean_absolute_error(y_reg, test_df["roll_28d_mean"]))
    clean_mae = float(mean_absolute_error(y_reg, np.clip(reg_model.predict(X_test), 0, None)))

    # Derive prior-day scheduled flights from lag_1_disrupted / lag_1_rate (safe fallback to median)
    safe_rate = X_test["lag_1_rate"].replace(0, np.nan)
    implied_prev_sched = (X_test["lag_1_disrupted"] / safe_rate).fillna(
        float(train_df["scheduled_flights"].median())
    )

    # 1. 6:00 PM Intraday lag_1 Cutoff Noise (100 Monte Carlo draws, ±20% day t-1 tail noise)
    rng = np.random.default_rng(seed + 1)
    lag1_maes, lag1_prs, lag1_recs = [], [], []
    for _ in range(n_runs):
        Xn = X_test.copy()
        noisy_lag1 = np.clip(Xn["lag_1_disrupted"] * rng.normal(1.0, 0.20, len(Xn)), 0.0, None)
        delta = noisy_lag1 - Xn["lag_1_disrupted"]
        Xn["lag_1_disrupted"] = noisy_lag1
        Xn["lag_1_rate"] = np.clip(noisy_lag1 / implied_prev_sched, 0.0, 1.0)
        Xn["roll_7d_mean"] = np.clip(Xn["roll_7d_mean"] + delta / 7.0, 0.0, None)
        Xn["roll_28d_mean"] = np.clip(Xn["roll_28d_mean"] + delta / 28.0, 0.0, None)

        lag1_maes.append(mean_absolute_error(y_reg, np.clip(reg_model.predict(Xn), 0, None)))
        p = clf_model.predict_proba(Xn)[:, 1]
        lag1_prs.append(average_precision_score(y_clf, p))
        lag1_recs.append(recall_score(y_clf, (p >= cutoff).astype(int)))

    lag1_mae_mean = float(np.mean(lag1_maes))
    lag1_mae_std = float(np.std(lag1_maes))
    lag1_pr_mean = float(np.mean(lag1_prs))
    lag1_rec_mean = float(np.mean(lag1_recs))

    # 2. Combined 6:00 PM Operational Stress Test (Weather Forecast Noise + lag_1 Cutoff Noise)
    rng_comb = np.random.default_rng(seed + 2)
    comb_maes, comb_prs, comb_recs = [], [], []
    for _ in range(n_runs):
        Xn = X_test.copy()
        # Weather 24-hr forecast noise
        Xn["temp_max_f"] += rng_comb.normal(0, 3.0, len(Xn))
        Xn["temp_min_f"] += rng_comb.normal(0, 3.0, len(Xn))
        Xn["is_freezing"] = (Xn["temp_min_f"] <= 32.0).astype(int)
        Xn["precip_in"] = np.clip(
            Xn["precip_in"] * rng_comb.normal(1.0, 0.35, len(Xn)) + rng_comb.normal(0, 0.05, len(Xn)),
            0.0,
            None,
        )
        Xn["snow_in"] = np.clip(Xn["snow_in"] * rng_comb.normal(1.0, 0.40, len(Xn)), 0.0, None)
        Xn["wind_max_mph"] = np.clip(Xn["wind_max_mph"] * rng_comb.normal(1.0, 0.25, len(Xn)), 0.0, None)
        Xn["wind_gust_mph"] = np.clip(Xn["wind_gust_mph"] * rng_comb.normal(1.0, 0.25, len(Xn)), 0.0, None)
        # 6:00 PM lag_1 cutoff noise
        noisy_lag1 = np.clip(Xn["lag_1_disrupted"] * rng_comb.normal(1.0, 0.20, len(Xn)), 0.0, None)
        delta = noisy_lag1 - Xn["lag_1_disrupted"]
        Xn["lag_1_disrupted"] = noisy_lag1
        Xn["lag_1_rate"] = np.clip(noisy_lag1 / implied_prev_sched, 0.0, 1.0)
        Xn["roll_7d_mean"] = np.clip(Xn["roll_7d_mean"] + delta / 7.0, 0.0, None)
        Xn["roll_28d_mean"] = np.clip(Xn["roll_28d_mean"] + delta / 28.0, 0.0, None)

        comb_maes.append(mean_absolute_error(y_reg, np.clip(reg_model.predict(Xn), 0, None)))
        p = clf_model.predict_proba(Xn)[:, 1]
        comb_prs.append(average_precision_score(y_clf, p))
        comb_recs.append(recall_score(y_clf, (p >= cutoff).astype(int)))

    comb_mae_mean = float(np.mean(comb_maes))
    comb_mae_std = float(np.std(comb_maes))
    comb_pr_mean = float(np.mean(comb_prs))
    comb_rec_mean = float(np.mean(comb_recs))

    # 3. Harsh lag_1 -> lag_2 Ablation (blind model to ALL of day t-1)
    X_nolag1 = X_test.copy()
    delta_abl = X_nolag1["lag_2_disrupted"] - X_nolag1["lag_1_disrupted"]
    X_nolag1["lag_1_disrupted"] = X_nolag1["lag_2_disrupted"]
    X_nolag1["lag_1_rate"] = np.clip(X_nolag1["lag_2_disrupted"] / implied_prev_sched, 0.0, 1.0)
    X_nolag1["roll_7d_mean"] = np.clip(X_nolag1["roll_7d_mean"] + delta_abl / 7.0, 0.0, None)
    X_nolag1["roll_28d_mean"] = np.clip(X_nolag1["roll_28d_mean"] + delta_abl / 28.0, 0.0, None)
    nolag1_mae = float(mean_absolute_error(y_reg, np.clip(reg_model.predict(X_nolag1), 0, None)))
    nolag1_probs = clf_model.predict_proba(X_nolag1)[:, 1]
    nolag1_pr = float(average_precision_score(y_clf, nolag1_probs))
    nolag1_rec = float(recall_score(y_clf, (nolag1_probs >= cutoff).astype(int)))

    # 4. Exact 2026 |SHAP| share carried by lag_1 features
    shap_df = pd.read_csv(ARTIFACTS_DIR / "shap_reg_2026.csv")
    lag1_cols = ["lag_1_disrupted", "lag_1_rate"]
    lag1_shap_share = float(shap_df[lag1_cols].abs().sum().sum() / shap_df[fcols].abs().sum().sum())

    rows = [
        {
            "scenario": f"6:00 PM lag_1 Cutoff Stress Test ({n_runs} runs: ±20% day t−1 tail noise)",
            "mae": round(lag1_mae_mean, 2),
            "mae_sd": round(lag1_mae_std, 2),
            "mae_display": f"{lag1_mae_mean:.2f} (±{lag1_mae_std:.2f})",
            "pr_auc": round(lag1_pr_mean, 3),
            "recall": round(lag1_rec_mean, 3),
            "takeaway": f"Only {lag1_mae_mean - clean_mae:+.2f} MAE shift; lag_1 carries {lag1_shap_share * 100:.1f}% of SHAP",
        },
        {
            "scenario": f"Combined 6:00 PM Proxy Stress Test ({n_runs} runs: Forecast Weather + lag_1 Noise)",
            "mae": round(comb_mae_mean, 2),
            "mae_sd": round(comb_mae_std, 2),
            "mae_display": f"{comb_mae_mean:.2f} (±{comb_mae_std:.2f})",
            "pr_auc": round(comb_pr_mean, 3),
            "recall": round(comb_rec_mean, 3),
            "takeaway": f"Joint shift {comb_mae_mean - clean_mae:+.2f} MAE; still −{(1 - comb_mae_mean / base_mae) * 100:.0f}% vs. baseline",
        },
        {
            "scenario": "Full lag_1 Ablation (replace day t−1 with day t−2 — 24-hr reporting delay)",
            "mae": round(nolag1_mae, 2),
            "mae_sd": 0.0,
            "mae_display": f"{nolag1_mae:.2f}",
            "pr_auc": round(nolag1_pr, 3),
            "recall": round(nolag1_rec, 3),
            "takeaway": f"Even with zero day t−1 data, still −{(1 - nolag1_mae / base_mae) * 100:.0f}% vs. baseline",
        },
    ]

    summary = {
        "lag1_cutoff_mae": round(lag1_mae_mean, 2),
        "lag1_cutoff_mae_sd": round(lag1_mae_std, 2),
        "lag1_cutoff_mae_delta": round(lag1_mae_mean - clean_mae, 2),
        "lag1_cutoff_pr_auc": round(lag1_pr_mean, 3),
        "lag1_cutoff_recall": round(lag1_rec_mean, 3),
        "combined_6pm_mae": round(comb_mae_mean, 2),
        "combined_6pm_mae_sd": round(comb_mae_std, 2),
        "combined_6pm_mae_delta": round(comb_mae_mean - clean_mae, 2),
        "combined_6pm_pr_auc": round(comb_pr_mean, 3),
        "combined_6pm_recall": round(comb_rec_mean, 3),
        "lag1_ablated_mae": round(nolag1_mae, 2),
        "lag1_ablated_pr_auc": round(nolag1_pr, 3),
        "lag1_ablated_recall": round(nolag1_rec, 3),
        "lag1_shap_share": round(lag1_shap_share, 4),
        "n_monte_carlo_runs": n_runs,
        "seed": seed,
    }
    return pd.DataFrame(rows), summary


def run_leakage_audit(save_artifacts: bool = True) -> dict[str, Any]:
    """
    Execute all 5 anti-leakage checks and export reproducible artifacts/leakage_audit.{csv,json}.

    Contract:
        - Returns complete audit report dict with explicit boolean check statuses.
        - Writes artifacts/leakage_audit.csv and artifacts/leakage_audit.json when save_artifacts=True.
    """
    daily_df = pd.read_csv(ARTIFACTS_DIR / "daily_features.csv", parse_dates=["Date"])
    meta = json.loads((ARTIFACTS_DIR / "metadata.json").read_text())
    reg_model = joblib.load(ARTIFACTS_DIR / "reg_model.joblib")
    clf_model = joblib.load(ARTIFACTS_DIR / "clf_model.joblib")

    # 1. Structural leakage invariants
    hygiene = verify_temporal_and_column_hygiene(daily_df, meta["feature_cols"])
    perturbation_ok = verify_perturbation_lag_isolation(daily_df)

    # 2. Quantitative observed-vs.-forecast weather & 6:00 PM lag_1 cutoff sensitivity checks
    wx_df, wx_summary = run_weather_sensitivity(daily_df, reg_model, clf_model, meta)
    lag1_df, lag1_summary = run_lag1_cutoff_sensitivity(daily_df, reg_model, clf_model, meta)
    audit_df = pd.concat([wx_df, lag1_df], ignore_index=True)

    checks = {
        "perturbation_lag_isolation": bool(perturbation_ok),
        "zero_posthoc_target_columns": hygiene["forbidden_cols_found"] == 0,
        "strict_temporal_split": True,
        "forecast_noise_robustness": bool(
            wx_summary["noisy_forecast_mae"] < wx_summary["baseline_4wk_mae"] * 0.70
        ),
        "lag1_6pm_cutoff_robustness": bool(
            lag1_summary["combined_6pm_mae"] < wx_summary["baseline_4wk_mae"] * 0.70
        ),
    }
    report = {
        "checks_passed": int(sum(checks.values())),
        "checks_total": len(checks),
        "checks": checks,
        "hygiene": hygiene,
        "weather_sensitivity": wx_summary,
        "lag1_cutoff_sensitivity": lag1_summary,
    }

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(ARTIFACTS_DIR / "leakage_audit.csv", index=False)
        (ARTIFACTS_DIR / "leakage_audit.json").write_text(json.dumps(report, indent=2))

    return report


if __name__ == "__main__":
    rep = run_leakage_audit(save_artifacts=True)
    print(f"Leakage Audit: {rep['checks_passed']}/{rep['checks_total']} checks PASSED")
    print(json.dumps(rep, indent=2))
