"""
Automated anti-leakage verification test suite for Sea-Tac Tomorrow.

Intent:
    Provide a one-command automated test suite verifying every data-leakage defense:
    no post-hoc target columns in features, strict chronological train/val/test
    separation, perturbation proof that day T lags cannot read day T or T+1, and
    24-hour forecast-noise + zero-weather ablation robustness on held-out 2026.

Run:
    .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import unittest

import joblib
import pandas as pd

from src.data import FEATURE_COLS
from src.leakage_audit import (
    FORBIDDEN_TARGET_COLS,
    run_lag1_cutoff_sensitivity,
    run_weather_sensitivity,
    verify_perturbation_lag_isolation,
    verify_temporal_and_column_hygiene,
)
from src.train import ARTIFACTS_DIR


class TestLeakageDefenses(unittest.TestCase):
    """Verify all five anti-leakage guarantees on the frozen Sea-Tac Tomorrow artifacts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.daily_df = pd.read_csv(ARTIFACTS_DIR / "daily_features.csv", parse_dates=["Date"])
        cls.meta = json.loads((ARTIFACTS_DIR / "metadata.json").read_text())
        cls.reg_model = joblib.load(ARTIFACTS_DIR / "reg_model.joblib")
        cls.clf_model = joblib.load(ARTIFACTS_DIR / "clf_model.joblib")

    def test_no_posthoc_target_columns_in_features(self) -> None:
        """Ensure zero post-departure or target columns exist in FEATURE_COLS or model metadata."""
        self.assertEqual(set(FEATURE_COLS).intersection(FORBIDDEN_TARGET_COLS), set())
        self.assertEqual(set(self.meta["feature_cols"]).intersection(FORBIDDEN_TARGET_COLS), set())

    def test_strict_chronological_temporal_splits(self) -> None:
        """Ensure Train (2023-2024) < Val (2025) < Held-Out Test (2026) with zero overlap."""
        hygiene = verify_temporal_and_column_hygiene(self.daily_df, self.meta["feature_cols"])
        self.assertEqual(hygiene["forbidden_cols_found"], 0)
        self.assertIn("2026-01-01", hygiene["test_range"])

    def test_perturbation_zero_future_flight_leakage(self) -> None:
        """Mutate day T and T+1 disruptions by +999; day T lag/rolling vector must be bit-for-bit unchanged."""
        self.assertTrue(verify_perturbation_lag_isolation(self.daily_df))

    def test_forecast_noise_and_zero_weather_ablation_still_beat_baseline(self) -> None:
        """Confirm frozen 2026 models remain strong under realistic 24-hr forecast error and zero weather."""
        audit_df, summary = run_weather_sensitivity(
            self.daily_df, self.reg_model, self.clf_model, self.meta, n_runs=100, seed=42
        )
        self.assertEqual(len(audit_df), 3)
        # Forecast noise must add < 1.0 flight of MAE and still crush 4-week baseline by >30%
        self.assertLess(summary["noisy_forecast_mae_delta"], 1.0)
        self.assertLess(summary["noisy_forecast_mae"], summary["baseline_4wk_mae"] * 0.70)
        # Zero-weather ablation must still clearly beat 4-week baseline and show >75% non-weather signal
        self.assertLess(summary["zero_weather_mae"], summary["baseline_4wk_mae"] * 0.70)
        self.assertGreater(summary["non_weather_shap_share"], 0.75)
        self.assertGreater(summary["noisy_forecast_pr_auc"], 0.60)

    def test_lag1_6pm_cutoff_and_combined_proxy_noise_still_beat_baseline(self) -> None:
        """Confirm frozen 2026 models stay well below baseline under 6:00 PM lag_1 tail noise and combined noise."""
        lag_df, summary = run_lag1_cutoff_sensitivity(
            self.daily_df, self.reg_model, self.clf_model, self.meta, n_runs=100, seed=42
        )
        self.assertEqual(len(lag_df), 3)
        # 6:00 PM lag_1 noise alone and combined weather+lag_1 noise must stay well below 70% of 4-wk baseline MAE
        # and maintain > 3x the 0.185 2026 High-Alert base rate in PR-AUC (> 0.555)
        self.assertLess(summary["lag1_cutoff_mae_delta"], 2.0)
        self.assertLess(summary["combined_6pm_mae"], 32.82 * 0.70)
        self.assertGreater(summary["combined_6pm_pr_auc"], 0.555)
        # Even completely blinding the model to day t-1 (lag_1 -> lag_2) must beat the 4-week baseline decisively
        self.assertLess(summary["lag1_ablated_mae"], 32.82 * 0.85)


if __name__ == "__main__":
    unittest.main()
