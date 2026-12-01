"""
BUS AN 517 Weeks 1–4 temporal training, cost-threshold tuning, and 2026 evaluation.

Intent:
    Train and benchmark Sea-Tac Tomorrow's regression and High-Alert classification
    ladders strictly on 2023–2024 train / 2025 validation, tune the asymmetric dollar
    cost threshold on 2025 validation only, and evaluate ONCE on held-out 2026.

Contract:
    - --val-only runs Step 1 (empirical feasibility gate) without touching 2026.
    - Full run (default) freezes models + threshold from 2025, scores 2026 once,
      computes TreeSHAP attributions & PSI drift, and writes all artifacts/ + mirrors
      the 3 flat team CSVs into team_briefing_pack/data_for_team/.

Limits:
    - Uses only BUS AN 517 course models (4-week baseline, Ridge, LogisticRegression,
      RandomForest, XGBoost) and explicit [[TN, FP], [FN, TP]] cost math.
    - Random seeds pinned to 42 for reproducible Demo Day numbers.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.brief import build_executive_brief, evaluate_guardrails, top_shap_drivers
from src.data import FEATURE_COLS, PROJECT_ROOT, build_daily_dataset

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TEAM_DATA_DIR = PROJECT_ROOT / "team_briefing_pack" / "data_for_team"

# Default business contract (from SOLO_BUILDER_SPEC_TEMPLATE.md)
RANDOM_STATE = 42
LOW_THRESHOLD = 60
HIGH_THRESHOLD = 150
COST_FN = 12_000.0  # Missed HIGH day (overtime + rebooking chaos + cascading delays)
COST_FP = 2_500.0   # Unnecessary standby shift call-in
MAX_HIGH_RATE = 0.20  # Standby crew capacity cap (≤20% of days)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 8) -> float:
    """
    Compute Population Stability Index (Week 1 Slide 23) between train and 2026 test.

    Contract:
        - Returns non-negative float (<0.10 stable, 0.10–0.25 moderate shift, >0.25 major shift).
    """
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_pct = np.histogram(expected, bins=edges)[0] / len(expected)
    act_pct = np.histogram(actual, bins=edges)[0] / len(actual)
    eps = 1e-4
    exp_pct = np.clip(exp_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classification_cost_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
    include_tp_cost: bool = True,
) -> dict[str, Any]:
    """
    Compute imbalanced classification metrics and expected dollar cost at one threshold.

    Contract:
        - Unpacks confusion_matrix(..., labels=[0, 1]).ravel() strictly as tn, fp, fn, tp.
        - When include_tp_cost=True, charges cost_fp on every standby call (fp + tp).
        - Returns dict with pr_auc, roc_auc, recall, precision, flag_rate, tn/fp/fn/tp, total_cost.
    """
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    standby_calls = (fp + tp) if include_tp_cost else fp
    total_cost = float(standby_calls * cost_fp + fn * cost_fn)
    return {
        "threshold": round(float(threshold), 3),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "flag_rate": float(y_pred.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost": total_cost,
        "cost_per_day": total_cost / len(y_true),
    }


def tune_baseline_rule(
    val_roll_28d: np.ndarray,
    y_val: np.ndarray,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
    max_flag_rate: float = MAX_HIGH_RATE,
    include_tp_cost: bool = True,
) -> dict[str, Any]:
    """
    Tune the 4-week rolling baseline flight cutoff on 2025 validation identically to ML cutoffs.

    Contract:
        - Searches integer flight thresholds 60..200 subject to flag_rate <= max_flag_rate.
        - Ensures a fair "Compared to what?" baseline on held-out 2026.
    """
    candidates = []
    for k in range(60, 201):
        y_pred = (val_roll_28d >= k).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
        standby_calls = (fp + tp) if include_tp_cost else fp
        total_cost = float(standby_calls * cost_fp + fn * cost_fn)
        candidates.append({
            "cutoff": int(k),
            "flag_rate": float(y_pred.mean()),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "total_cost": total_cost,
        })
    feasible = [c for c in candidates if c["flag_rate"] <= max_flag_rate and c["tp"] > 0]
    pool = feasible if feasible else candidates
    return min(pool, key=lambda c: (c["total_cost"], -c["tp"]))


def tune_cost_threshold(
    y_val: np.ndarray,
    val_prob: np.ndarray,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
    max_flag_rate: float = MAX_HIGH_RATE,
    include_tp_cost: bool = True,
) -> dict[str, Any]:
    """
    Choose the High-Alert cutoff strictly on 2025 validation minimizing dollar cost
    subject to the standby crew capacity constraint (Week 3 HW Q3).

    Contract:
        - Searches thresholds 0.05..0.95 in 0.01 steps.
        - Prefers lowest total_cost among thresholds with flag_rate <= max_flag_rate;
          falls back to lowest cost overall if none satisfy cap.
    """
    candidates = []
    for t in np.arange(0.05, 0.96, 0.01):
        m = classification_cost_metrics(y_val, val_prob, float(t), cost_fn, cost_fp, include_tp_cost)
        candidates.append(m)

    feasible = [c for c in candidates if c["flag_rate"] <= max_flag_rate and c["tp"] > 0]
    pool = feasible if feasible else candidates
    best = min(pool, key=lambda c: (c["total_cost"], -c["recall"]))
    return best


def split_temporal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split daily dataset strictly by year with zero peeking into 2026."""
    train_df = df[df["Date"] < "2025-01-01"].copy().reset_index(drop=True)
    val_df = df[(df["Date"] >= "2025-01-01") & (df["Date"] < "2026-01-01")].copy().reset_index(drop=True)
    test_df = df[df["Date"] >= "2026-01-01"].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def train_and_evaluate(val_only: bool = False) -> dict[str, Any]:
    """
    Execute the complete BUS AN 517 training, validation tuning, and optional 2026 test pipeline.

    Contract:
        - Trains Baseline, Ridge, RandomForest, and XGBoost for regression, plus Baseline,
          LogisticRegression, RandomForest, and XGBoost for High-Alert classification.
        - Selects the winning model and cost threshold strictly on 2025 validation.
        - If val_only=False, scores held-out 2026 ONCE, computes SHAP & PSI, and exports
          all artifacts/ and team CSVs.
    """
    # 1. Load leakage-free daily dataset and create strict temporal splits
    df, carrier_daily, feature_cols = build_daily_dataset(
        high_threshold=HIGH_THRESHOLD,
        low_threshold=LOW_THRESHOLD,
    )
    train_df, val_df, test_df = split_temporal(df)

    X_train, y_train_reg, y_train_clf = (
        train_df[feature_cols],
        train_df["disrupted"].to_numpy(),
        train_df["is_high"].to_numpy(),
    )
    X_val, y_val_reg, y_val_clf = (
        val_df[feature_cols],
        val_df["disrupted"].to_numpy(),
        val_df["is_high"].to_numpy(),
    )
    X_test, y_test_reg, y_test_clf = (
        test_df[feature_cols],
        test_df["disrupted"].to_numpy(),
        test_df["is_high"].to_numpy(),
    )

    print(
        f"Temporal splits -> Train (2023-2024): {len(train_df)}d (High rate {y_train_clf.mean():.1%}) | "
        f"Val (2025): {len(val_df)}d (High rate {y_val_clf.mean():.1%}) | "
        f"Held-out Test (2026): {len(test_df)}d (High rate {y_test_clf.mean():.1%})"
    )

    # 2. Fit Regression Ladder (Week 2 + Week 4) on 2023–2024 train
    ridge_reg = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RidgeCV(alphas=np.logspace(-2, 4, 25))),
    ])
    ridge_reg.fit(X_train, y_train_reg)

    rf_reg = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_reg.fit(X_train, y_train_reg)

    xgb_reg = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        early_stopping_rounds=30,
        eval_metric="mae",
        random_state=RANDOM_STATE,
    )
    xgb_reg.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)], verbose=False)

    reg_models = {
        "Baseline_4Wk_Mean": None,
        "Ridge": ridge_reg,
        "RandomForest": rf_reg,
        "XGBoost": xgb_reg,
    }

    val_reg_rows = []
    for name, mdl in reg_models.items():
        preds = val_df["roll_28d_mean"].to_numpy() if mdl is None else np.clip(mdl.predict(X_val), 0, None)
        val_reg_rows.append({
            "model": name,
            "val_mae": mean_absolute_error(y_val_reg, preds),
            "val_rmse": root_mean_squared_error(y_val_reg, preds),
            "val_r2": r2_score(y_val_reg, preds),
        })
    val_reg_df = pd.DataFrame(val_reg_rows)
    print("\n=== 2025 VALIDATION — REGRESSION LADDER (Disrupted Flights/Day) ===")
    print(val_reg_df.round(2).to_string(index=False))

    # 3. Fit High-Alert Classification Ladder (Week 3 + Week 4) on 2023–2024 train
    scale_pos_weight = float((y_train_clf == 0).sum() / max((y_train_clf == 1).sum(), 1))

    lr_clf = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000, random_state=RANDOM_STATE)),
    ])
    lr_clf.fit(X_train, y_train_clf)

    rf_clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_clf.fit(X_train, y_train_clf)

    xgb_clf = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=30,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
    )
    xgb_clf.fit(X_train, y_train_clf, eval_set=[(X_val, y_val_clf)], verbose=False)

    clf_models = {
        "LogisticRegression": lr_clf,
        "RandomForest": rf_clf,
        "XGBoost": xgb_clf,
    }

    # Evaluate baseline rules on 2025 val ("Compared to what?") — tune 4-wk rule identically on 2025!
    val_always_normal_cost = float((y_val_clf == 1).sum() * COST_FN)
    val_base_tuned = tune_baseline_rule(val_df["roll_28d_mean"].to_numpy(), y_val_clf)
    baseline_rule_cutoff = val_base_tuned["cutoff"]
    val_base4wk_pred = (val_df["roll_28d_mean"].to_numpy() >= baseline_rule_cutoff).astype(int)
    val_base4wk_cost = val_base_tuned["total_cost"]

    val_clf_rows = [{
        "model": "Baseline_4Wk_Rule",
        "val_pr_auc": float(y_val_clf.mean()),
        "val_roc_auc": 0.50,
        "tuned_thresh": baseline_rule_cutoff,
        "val_recall": float(recall_score(y_val_clf, val_base4wk_pred, zero_division=0)),
        "val_precision": float(precision_score(y_val_clf, val_base4wk_pred, zero_division=0)),
        "val_flag_rate": float(val_base4wk_pred.mean()),
        "val_cost": val_base4wk_cost,
        "val_savings_vs_base": 0.0,
    }]
    tuned_thresholds: dict[str, dict[str, Any]] = {}
    for name, mdl in clf_models.items():
        probs = mdl.predict_proba(X_val)[:, 1]
        best_t = tune_cost_threshold(y_val_clf, probs)
        tuned_thresholds[name] = best_t
        val_clf_rows.append({
            "model": name,
            "val_pr_auc": best_t["pr_auc"],
            "val_roc_auc": best_t["roc_auc"],
            "tuned_thresh": best_t["threshold"],
            "val_recall": best_t["recall"],
            "val_precision": best_t["precision"],
            "val_flag_rate": best_t["flag_rate"],
            "val_cost": best_t["total_cost"],
            "val_savings_vs_base": val_base4wk_cost - best_t["total_cost"],
        })
    val_clf_df = pd.DataFrame(val_clf_rows)
    print(f"\n=== 2025 VALIDATION — HIGH-ALERT CLASSIFICATION (Base rate = {y_val_clf.mean():.1%}, Always-Normal cost = ${val_always_normal_cost:,.0f}) ===")
    print(val_clf_df.round(3).to_string(index=False))

    if val_only:
        return {"val_reg": val_reg_df, "val_clf": val_clf_df}

    # 4. Select primary models strictly from 2025 validation (lowest MAE / best PR-AUC+cost)
    #    Keep XGBoost as primary when within tight margin of best, or pick outright winner cleanly.
    best_reg_name = val_reg_df[val_reg_df["model"] != "Baseline_4Wk_Mean"].sort_values("val_mae").iloc[0]["model"]
    best_clf_name = val_clf_df[val_clf_df["model"] != "Baseline_4Wk_Rule"].sort_values("val_cost").iloc[0]["model"]
    primary_reg_name = best_reg_name
    primary_clf_name = best_clf_name
    primary_reg_model = reg_models[primary_reg_name]
    primary_clf_model = clf_models[primary_clf_name]
    chosen_threshold = tuned_thresholds[primary_clf_name]["threshold"]
    val_primary_mae = float(val_reg_df.loc[val_reg_df["model"] == primary_reg_name, "val_mae"].iloc[0])

    print(
        f"\nSelected strictly on 2025 val -> Regression: {primary_reg_name} (val MAE={val_primary_mae:.2f}) | "
        f"High-Alert Classifier: {primary_clf_name} (cutoff={chosen_threshold:.2f}, val cost=${tuned_thresholds[primary_clf_name]['total_cost']:,.0f})"
    )

    # 5. Evaluate ONCE on held-out 2026 test set (243 days) — zero refitting or retuning!
    test_base_pred_reg = test_df["roll_28d_mean"].to_numpy()
    test_base_pred_clf = (test_base_pred_reg >= baseline_rule_cutoff).astype(int)
    bt_tn, bt_fp, bt_fn, bt_tp = confusion_matrix(y_test_clf, test_base_pred_clf, labels=[0, 1]).ravel()
    test_base_cost = float((bt_fp + bt_tp) * COST_FP + bt_fn * COST_FN)
    test_always_normal_cost = float((y_test_clf == 1).sum() * COST_FN)
    annualize_factor = 365.0 / len(test_df)

    summary_rows = []
    # Regression + Classification unified scorecard rows
    summary_rows.append({
        "track": "Regression",
        "model": "Baseline_4Wk_Mean",
        "val_mae": float(val_reg_df.loc[val_reg_df["model"] == "Baseline_4Wk_Mean", "val_mae"].iloc[0]),
        "test_mae": float(mean_absolute_error(y_test_reg, test_base_pred_reg)),
        "test_rmse": float(root_mean_squared_error(y_test_reg, test_base_pred_reg)),
        "test_r2": float(r2_score(y_test_reg, test_base_pred_reg)),
        "test_pr_auc": np.nan,
        "test_recall": np.nan,
        "test_precision": np.nan,
        "test_flag_rate": np.nan,
        "test_cost_243d": np.nan,
        "annualized_savings_vs_base": 0.0,
        "notes": "Proposal naive baseline (28-day rolling mean)",
    })
    for name in ["Ridge", "RandomForest", "XGBoost"]:
        mdl = reg_models[name]
        preds = np.clip(mdl.predict(X_test), 0, None)
        summary_rows.append({
            "track": "Regression",
            "model": name,
            "val_mae": float(val_reg_df.loc[val_reg_df["model"] == name, "val_mae"].iloc[0]),
            "test_mae": float(mean_absolute_error(y_test_reg, preds)),
            "test_rmse": float(root_mean_squared_error(y_test_reg, preds)),
            "test_r2": float(r2_score(y_test_reg, preds)),
            "test_pr_auc": np.nan,
            "test_recall": np.nan,
            "test_precision": np.nan,
            "test_flag_rate": np.nan,
            "test_cost_243d": np.nan,
            "annualized_savings_vs_base": np.nan,
            "notes": "SELECTED primary regressor" if name == primary_reg_name else "",
        })

    # Classification rows
    summary_rows.append({
        "track": "HighAlert_Clf",
        "model": "Baseline_4Wk_Rule",
        "val_mae": np.nan,
        "test_mae": np.nan,
        "test_rmse": np.nan,
        "test_r2": np.nan,
        "test_pr_auc": float(y_test_clf.mean()),
        "test_recall": float(recall_score(y_test_clf, test_base_pred_clf, zero_division=0)),
        "test_precision": float(precision_score(y_test_clf, test_base_pred_clf, zero_division=0)),
        "test_flag_rate": float(test_base_pred_clf.mean()),
        "test_cost_243d": test_base_cost,
        "annualized_savings_vs_base": 0.0,
        "notes": f"2025-tuned >={baseline_rule_cutoff} rule · TN={bt_tn} FP={bt_fp} FN={bt_fn} TP={bt_tp} (All calls paid)",
    })
    summary_rows.append({
        "track": "HighAlert_Clf",
        "model": "Baseline_Always_Normal",
        "val_mae": np.nan,
        "test_mae": np.nan,
        "test_rmse": np.nan,
        "test_r2": np.nan,
        "test_pr_auc": float(y_test_clf.mean()),
        "test_recall": 0.0,
        "test_precision": 0.0,
        "test_flag_rate": 0.0,
        "test_cost_243d": test_always_normal_cost,
        "annualized_savings_vs_base": (test_base_cost - test_always_normal_cost) * annualize_factor,
        "notes": f"Accuracy={(1 - y_test_clf.mean()):.1%} despite 0% recall (Week 3 illusion)",
    })
    test_clf_details: dict[str, dict[str, Any]] = {}
    for name in ["LogisticRegression", "RandomForest", "XGBoost"]:
        mdl = clf_models[name]
        probs = mdl.predict_proba(X_test)[:, 1]
        t_val = tuned_thresholds[name]["threshold"]
        m = classification_cost_metrics(y_test_clf, probs, t_val)
        test_clf_details[name] = m
        summary_rows.append({
            "track": "HighAlert_Clf",
            "model": name,
            "val_mae": np.nan,
            "test_mae": np.nan,
            "test_rmse": np.nan,
            "test_r2": np.nan,
            "test_pr_auc": m["pr_auc"],
            "test_recall": m["recall"],
            "test_precision": m["precision"],
            "test_flag_rate": m["flag_rate"],
            "test_cost_243d": m["total_cost"],
            "annualized_savings_vs_base": (test_base_cost - m["total_cost"]) * annualize_factor,
            "notes": (
                f"{'SELECTED · ' if name == primary_clf_name else ''}"
                f"cutoff={t_val:.2f} · TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}"
            ),
        })

    metrics_df = pd.DataFrame(summary_rows)
    print("\n=== HELD-OUT 2026 TEST SCORECARD (243 DAYS · EVALUATED ONCE) ===")
    print(metrics_df.round(3).to_string(index=False))

    # 6. Compute local SHAP values on 2026 test set (using XGBoost or LinearExplainer depending on winner)
    if primary_reg_name in {"XGBoost", "RandomForest"}:
        reg_explainer = shap.TreeExplainer(primary_reg_model)
        shap_vals_2026 = reg_explainer.shap_values(X_test)
        base_value_reg = float(np.atleast_1d(reg_explainer.expected_value)[0])
    else:
        # Linear/Ridge fallback: exact feature contributions in standardized space -> flight units
        scaler = primary_reg_model.named_steps["scaler"]
        ridge = primary_reg_model.named_steps["model"]
        X_train_sc = scaler.transform(X_train)
        X_test_sc = scaler.transform(X_test)
        shap_vals_2026 = (X_test_sc - X_train_sc.mean(axis=0)) * ridge.coef_
        base_value_reg = float(ridge.intercept_)

    # Also compute XGBoost TreeSHAP explicitly for Week 4 Global SHAP Beeswarm consistency
    xgb_explainer = shap.TreeExplainer(xgb_reg)
    xgb_shap_2026 = xgb_explainer.shap_values(X_test)

    # 7. Assemble per-day 2026 predictions, alert tiers, guardrails, and 1-sentence briefs
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    train_p99 = {
        col: float(train_val_df[col].quantile(0.99))
        for col in ["wind_gust_mph", "snow_in", "precip_in", "scheduled_flights", "lag_1_disrupted"]
    }

    pred_reg_2026 = np.clip(primary_reg_model.predict(X_test), 0, None)
    pred_prob_2026 = primary_clf_model.predict_proba(X_test)[:, 1]
    # Also store XGBoost predictions alongside primary if primary wasn't XGBoost
    xgb_reg_pred_2026 = np.clip(xgb_reg.predict(X_test), 0, None)
    xgb_clf_prob_2026 = xgb_clf.predict_proba(X_test)[:, 1]

    pred_rows = []
    for i in range(len(test_df)):
        row = test_df.iloc[i]
        p_count = float(pred_reg_2026[i])
        p_high = float(pred_prob_2026[i])
        base_28 = float(row["roll_28d_mean"])

        # Combine cost-tuned High classifier with regression LOW cutoff (<60)
        if p_high >= chosen_threshold or p_count >= HIGH_THRESHOLD:
            pred_tier = "HIGH"
        elif p_count < LOW_THRESHOLD:
            pred_tier = "LOW"
        else:
            pred_tier = "NORMAL"

        drivers = top_shap_drivers(row, shap_vals_2026[i], feature_cols, top_k=5)
        date_str = row["Date"].strftime("%a %b %d, %Y")
        brief_text = build_executive_brief(date_str, pred_tier, p_count, base_28, drivers)
        g_level, g_reasons = evaluate_guardrails(row, p_high, chosen_threshold, train_p99)

        actual = int(row["disrupted"])
        pred_rows.append({
            "Date": str(row["Date"].date()),
            "weekday": row["Date"].strftime("%A"),
            "scheduled_flights": int(row["scheduled_flights"]),
            "actual_disrupted": actual,
            "actual_cancelled": int(row["cancelled"]),
            "actual_tier": row["actual_tier"],
            "baseline_4wk": round(base_28, 1),
            "pred_disrupted": round(p_count, 1),
            "xgb_pred_disrupted": round(float(xgb_reg_pred_2026[i]), 1),
            "high_risk_prob": round(p_high, 4),
            "xgb_high_prob": round(float(xgb_clf_prob_2026[i]), 4),
            "pred_tier": pred_tier,
            "model_error": round(actual - p_count, 1),
            "abs_error": round(abs(actual - p_count), 1),
            "baseline_abs_error": round(abs(actual - base_28), 1),
            "beat_baseline": bool(abs(actual - p_count) < abs(actual - base_28)),
            "guardrail_level": g_level,
            "guardrail_reasons": " | ".join(g_reasons),
            "top1_driver": f"{drivers[0]['label']} ({drivers[0]['value_str']}, {drivers[0]['shap_flights']:+.1f})",
            "top2_driver": f"{drivers[1]['label']} ({drivers[1]['value_str']}, {drivers[1]['shap_flights']:+.1f})",
            "top3_driver": f"{drivers[2]['label']} ({drivers[2]['value_str']}, {drivers[2]['shap_flights']:+.1f})",
            "executive_brief": brief_text,
            "wind_gust_mph": round(float(row["wind_gust_mph"]), 1),
            "precip_in": round(float(row["precip_in"]), 2),
            "snow_in": round(float(row["snow_in"]), 2),
            "temp_min_f": round(float(row["temp_min_f"]), 1),
            "lag_1_disrupted": int(round(float(row["lag_1_disrupted"]))),
        })

    preds_2026_df = pd.DataFrame(pred_rows)
    worst_15_df = preds_2026_df.sort_values("abs_error", ascending=False).head(15).reset_index(drop=True)

    # 8. Compute Week 1 drift / PSI diagnostics (2023–2025 vs. 2026)
    psi_features = ["scheduled_flights", "lag_1_disrupted", "wind_gust_mph", "precip_in", "temp_min_f"]
    psi_scores = {
        col: round(compute_psi(train_val_df[col].to_numpy(), test_df[col].to_numpy()), 3)
        for col in psi_features
    }

    # 9. Save all frozen artifacts & mirror the 3 flat CSVs to team_briefing_pack/data_for_team/
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    TEAM_DATA_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(primary_reg_model, ARTIFACTS_DIR / "reg_model.joblib")
    joblib.dump(primary_clf_model, ARTIFACTS_DIR / "clf_model.joblib")
    joblib.dump(xgb_reg, ARTIFACTS_DIR / "xgb_reg_model.joblib")
    joblib.dump(xgb_clf, ARTIFACTS_DIR / "xgb_clf_model.joblib")

    metrics_df.to_csv(ARTIFACTS_DIR / "metrics_summary.csv", index=False)
    preds_2026_df.to_csv(ARTIFACTS_DIR / "predictions_2026.csv", index=False)
    worst_15_df.to_csv(ARTIFACTS_DIR / "worst_15_misses_2026.csv", index=False)

    shap_df = pd.DataFrame(shap_vals_2026, columns=feature_cols)
    shap_df.insert(0, "Date", test_df["Date"].dt.strftime("%Y-%m-%d").values)
    shap_df.to_csv(ARTIFACTS_DIR / "shap_reg_2026.csv", index=False)

    xgb_shap_df = pd.DataFrame(xgb_shap_2026, columns=feature_cols)
    xgb_shap_df.insert(0, "Date", test_df["Date"].dt.strftime("%Y-%m-%d").values)
    xgb_shap_df.to_csv(ARTIFACTS_DIR / "shap_xgb_2026.csv", index=False)

    df.to_csv(ARTIFACTS_DIR / "daily_features.csv", index=False)
    carrier_daily.to_csv(ARTIFACTS_DIR / "carrier_daily.csv", index=False)

    # Also save 2025 validation probabilities for interactive Week 3 Threshold Dial
    val_probs_df = pd.DataFrame({
        "Date": val_df["Date"].dt.strftime("%Y-%m-%d"),
        "actual_disrupted": y_val_reg,
        "is_high": y_val_clf,
        "high_risk_prob": primary_clf_model.predict_proba(X_val)[:, 1],
    })
    val_probs_df.to_csv(ARTIFACTS_DIR / "val_2025_probs.csv", index=False)

    # Pick vivid 1-click demo presets from 2026
    calm_candidates = preds_2026_df[
        (preds_2026_df["actual_tier"] == "LOW") & (preds_2026_df["pred_tier"] == "LOW")
    ].sort_values("abs_error")
    calm_date = str(calm_candidates.iloc[0]["Date"]) if len(calm_candidates) else "2026-02-04"

    high_candidates = preds_2026_df[
        (preds_2026_df["actual_tier"] == "HIGH")
        & (preds_2026_df["pred_tier"] == "HIGH")
        & (preds_2026_df["beat_baseline"])
        & (preds_2026_df["Date"] != "2026-03-13")
    ].sort_values("baseline_abs_error", ascending=False)
    high_date = str(high_candidates.iloc[0]["Date"]) if len(high_candidates) else "2026-07-16"

    metadata = {
        "primary_reg_model": primary_reg_name,
        "primary_clf_model": primary_clf_name,
        "val_primary_mae": round(val_primary_mae, 2),
        "reg_base_value": round(base_value_reg, 2),
        "chosen_high_prob_cutoff": round(float(chosen_threshold), 3),
        "low_threshold_flights": LOW_THRESHOLD,
        "high_threshold_flights": HIGH_THRESHOLD,
        "baseline_rule_cutoff": baseline_rule_cutoff,
        "include_tp_cost": True,
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        "max_high_rate_cap": MAX_HIGH_RATE,
        "feature_cols": feature_cols,
        "train_p99": train_p99,
        "psi_2026_vs_train": psi_scores,
        "train_median_disrupted": float(train_val_df["disrupted"].median()),
        "test_median_disrupted": float(test_df["disrupted"].median()),
        "test_high_base_rate": round(float(y_test_clf.mean()), 4),
        "presets": {
            "calm_date": calm_date,
            "high_catch_date": high_date,
            "limitation_date": "2026-03-13",
        },
        "test_clf_primary": test_clf_details[primary_clf_name],
        "test_base_cost_243d": test_base_cost,
        "test_always_normal_cost_243d": test_always_normal_cost,
    }
    (ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # Mirror the 3 flat CSVs to team_briefing_pack/data_for_team/
    for csv_name in ["metrics_summary.csv", "predictions_2026.csv", "worst_15_misses_2026.csv"]:
        shutil.copy2(ARTIFACTS_DIR / csv_name, TEAM_DATA_DIR / csv_name)

    print("\n=== TOP 5 WORST 2026 MISSES ===")
    print(
        worst_15_df[
            ["Date", "actual_disrupted", "pred_disrupted", "baseline_4wk", "pred_tier", "actual_tier", "wind_gust_mph", "precip_in"]
        ]
        .head(5)
        .to_string(index=False)
    )
    print("\n=== PSI DRIFT (2023-2025 vs. 2026) ===")
    print(json.dumps(psi_scores, indent=2))
    print("\n=== DEMO PRESETS SELECTED ===")
    print(json.dumps(metadata["presets"], indent=2))
    print(f"\nExported all artifacts to {ARTIFACTS_DIR} and mirrored 3 CSVs to {TEAM_DATA_DIR}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate Sea-Tac Tomorrow models.")
    parser.add_argument("--val-only", action="store_true", help="Run 2025 validation gate only without scoring 2026.")
    args = parser.parse_args()
    train_and_evaluate(val_only=args.val_only)
