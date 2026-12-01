"""Regression & invariant tests for grouped CV probing, online MDL, and dual-metric alignment."""

from __future__ import annotations

import numpy as np

from cot_faithfulness.probing import (
    compute_dual_metric_alignment,
    compute_online_mdl,
    evaluate_probe_cv,
    evaluate_surface_corruption_baseline,
    evaluate_within_corruption_type,
)
from cot_faithfulness.schema import ComponentPatchingStats


def test_probe_cv_on_pure_noise_is_at_chance_and_ci_brackets_auc() -> None:
    """Regression test for v1 Bug #10 (no data leakage; permutation p > 0.05 on noise; CI brackets AUC)."""
    rng = np.random.default_rng(42)
    n_samples = 120
    X_noise = rng.normal(0.0, 1.0, size=(n_samples, 32))
    y = np.array([0] * 60 + [1] * 60)
    groups = np.array([f"g_{i}" for i in range(n_samples)])

    metrics, oof_probs, coef = evaluate_probe_cv(
        X_noise,
        y,
        groups,
        probe_name="noise_probe",
        model_type="linear",
        n_splits=5,
        n_permutations=100,
        n_bootstrap=500,
        seed=42,
    )
    assert oof_probs.shape == (n_samples,)
    assert coef is not None and coef.shape == (32,)
    assert metrics.auc_ci_lower <= metrics.auc <= metrics.auc_ci_upper
    assert metrics.permutation_p_value is not None
    assert metrics.permutation_p_value > 0.05
    assert metrics.significant_above_chance is False
    assert metrics.online_mdl_bits is not None
    assert metrics.uniform_code_bits == float(n_samples)
    assert metrics.compression_ratio is not None
    assert metrics.compression_ratio < 1.15


def test_probe_cv_respects_group_boundaries_with_duplicate_twins() -> None:
    """Verify StratifiedGroupKFold prevents twin-group leakage even when twins are identical."""
    rng = np.random.default_rng(42)
    n_groups = 100
    # High-dimensional noise per group, duplicated 3x — ungrouped CV memorizes twins (>0.95 AUC)!
    X_unique = rng.normal(0.0, 1.0, size=(n_groups, 96))
    y_unique = np.array([i % 2 for i in range(n_groups)])
    X = np.repeat(X_unique, 3, axis=0)
    y = np.repeat(y_unique, 3)
    groups = np.repeat(np.array([f"grp_{i}" for i in range(n_groups)]), 3)

    grouped_metrics, _, _ = evaluate_probe_cv(
        X,
        y,
        groups,
        probe_name="twin_leakage_grouped",
        n_splits=5,
        n_permutations=40,
        n_bootstrap=200,
        compute_mdl=False,
        seed=42,
    )
    # Properly grouped CV stays near chance (~0.5), NOT leaking twins
    assert grouped_metrics.auc < 0.65
    assert grouped_metrics.significant_above_chance is False

    # Contrast: without grouping (unique ID per duplicate row), leakage inflates AUC to ~1.0
    ungrouped_metrics, _, _ = evaluate_probe_cv(
        X,
        y,
        np.array([f"row_{i}" for i in range(len(y))]),
        probe_name="twin_leakage_ungrouped_control",
        n_splits=5,
        n_permutations=0,
        n_bootstrap=0,
        compute_mdl=False,
        seed=42,
    )
    assert ungrouped_metrics.auc > 0.95


def test_probe_cv_detects_real_linear_signal_and_online_mdl_compresses() -> None:
    """Regression test for v1 Bug #11 (online MDL includes first-portion cost & compresses real signal)."""
    rng = np.random.default_rng(123)
    n_samples = 120
    y = np.array([0] * 60 + [1] * 60)
    groups = np.array([f"p_{i}" for i in range(n_samples)])
    X_noise = rng.normal(0.0, 1.0, size=(n_samples, 16))
    X = X_noise.copy()
    X[:, 0] += 3.0 * (2 * y - 1)  # strong linear signal in dim 0

    metrics, _, _ = evaluate_probe_cv(
        X,
        y,
        groups,
        probe_name="signal_probe",
        n_splits=5,
        n_permutations=100,
        n_bootstrap=500,
        seed=42,
    )
    assert metrics.auc > 0.95
    assert metrics.auc_ci_lower <= metrics.auc <= metrics.auc_ci_upper
    assert metrics.permutation_p_value is not None
    assert metrics.permutation_p_value < 0.01
    assert metrics.significant_above_chance is True
    assert metrics.compression_ratio is not None
    assert metrics.compression_ratio > 2.0

    mdl_sig, uniform_bits, ratio_sig = compute_online_mdl(X, y, groups, n_portions=10, c=0.1, seed=42)
    mdl_noise, _, ratio_noise = compute_online_mdl(X_noise, y, groups, n_portions=10, c=0.1, seed=42)
    assert uniform_bits == float(n_samples)
    # Must be strictly >= first-portion uniform cost (at least 6 bits) and compress strongly vs noise
    assert mdl_sig >= 6.0
    assert ratio_sig > 1.75
    assert ratio_noise < 1.10
    assert mdl_sig < mdl_noise * 0.60


def test_surface_confound_and_within_corruption_controls() -> None:
    rng = np.random.default_rng(99)
    n_samples = 120
    ctypes = ["units_step_error"] * 40 + ["tens_step_error"] * 40 + ["both_steps_error"] * 40
    # Balanced labels inside every corruption type -> surface baseline must be at chance
    y = np.array(([0] * 20 + [1] * 20) * 3)
    groups = np.array([f"g_{i}" for i in range(n_samples)])
    X = rng.normal(0.0, 1.0, size=(n_samples, 8))
    X[:, 0] += 2.5 * (2 * y - 1)

    surf = evaluate_surface_corruption_baseline(ctypes, y, groups, n_permutations=40, n_bootstrap=200, seed=42)
    assert surf.auc < 0.60
    assert surf.significant_above_chance is False

    within = evaluate_within_corruption_type(X, y, groups, ctypes, n_permutations=40, n_bootstrap=200, seed=42)
    assert set(within.keys()) == {"units_step_error", "tens_step_error", "both_steps_error"}
    for m in within.values():
        assert m.auc > 0.90


def test_dual_metric_gates_on_chance_and_detects_convergence() -> None:
    """Regression test for v1 Bug #12 (dual-metric gated invalid at chance; convergent on aligned circuit)."""
    rng = np.random.default_rng(42)
    n_samples = 120
    y = np.array([0] * 60 + [1] * 60)
    groups = np.array([f"g_{i}" for i in range(n_samples)])

    # 8 heads with monotonically increasing true causal + discriminative strength
    strengths = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9]
    head_acts: dict[str, np.ndarray] = {}
    head_stats: list[ComponentPatchingStats] = []
    for idx, s in enumerate(strengths):
        name = f"L3H{idx}"
        feat = rng.normal(0.0, 1.0, size=(n_samples, 4))
        feat[:, 0] += (3.5 * s) * (2 * y - 1)
        head_acts[name] = feat
        head_stats.append(
            ComponentPatchingStats(
                component=name,
                layer=3,
                head=idx,
                component_type="head_z",
                n_valid=40,
                median_restoration=s,
                iqr_restoration=0.05,
                trimmed_mean_restoration=s,
                mean_restoration=s,
                std_restoration=0.03,
                ci_lower=s - 0.02,
                ci_upper=s + 0.02,
                median_delta_logprob=s * 4.0,
                mean_delta_logprob=s * 4.0,
            )
        )

    X_concat = np.concatenate([head_acts[f"L3H{i}"] for i in range(len(strengths))], axis=1)
    sig_probe, _, sig_coef = evaluate_probe_cv(
        X_concat, y, groups, probe_name="circuit_linear", n_permutations=100, n_bootstrap=300, seed=42
    )
    assert sig_probe.significant_above_chance is True

    dual_sig = compute_dual_metric_alignment(
        head_acts,
        y,
        groups,
        head_stats,
        sig_probe,
        seed=42,
        joint_mean_abs_coef=sig_coef,
    )
    assert dual_sig.gated_valid is True
    assert dual_sig.interpretation == "convergent"
    assert dual_sig.spearman_rho > 0.7
    assert dual_sig.spearman_p_value < 0.05
    assert dual_sig.per_head_auc_spearman_rho is not None
    assert dual_sig.per_head_auc_spearman_rho > 0.7
    assert dual_sig.per_head_auc_spearman_p is not None
    assert dual_sig.per_head_auc_spearman_p < 0.05
    assert dual_sig.top_by_restoration == "L3H7"

    # Guard permutation_p_value=None when significant_above_chance=True (no TypeError in gate_reason)
    none_p_probe = sig_probe.model_copy(update={"permutation_p_value": None})
    dual_none_p = compute_dual_metric_alignment(
        head_acts, y, groups, head_stats, none_p_probe, seed=42, joint_mean_abs_coef=sig_coef
    )
    assert dual_none_p.gated_valid is True
    assert "perm_p=n/a" in dual_none_p.gate_reason

    # Now gate when probe is at chance -> MUST return gated_valid=False, interpretation="probe_at_chance"
    chance_probe = sig_probe.model_copy(
        update={"auc": 0.51, "permutation_p_value": 0.48, "significant_above_chance": False}
    )
    dual_gated = compute_dual_metric_alignment(head_acts, y, groups, head_stats, chance_probe, seed=42)
    assert dual_gated.gated_valid is False
    assert dual_gated.interpretation == "probe_at_chance"


def test_probe_cv_nan_inf_sanitization_empty_guards_and_fixed_c_null() -> None:
    """Verify NaN/Inf inputs, empty datasets, and symmetric tune_c=False permutation null."""
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(60, 6))
    y = np.array([0] * 30 + [1] * 30)
    groups = np.array([f"g_{i}" for i in range(60)])
    X[:, 0] += 2.5 * (2 * y - 1)
    X[0, 1] = np.nan
    X[1, 2] = np.inf
    X[2, 3] = -np.inf

    metrics, oof, coef = evaluate_probe_cv(
        X,
        y,
        groups,
        probe_name="sanitized_fixed_c",
        c_grid=(0.1, 1.0),
        n_splits=5,
        n_permutations=25,
        n_bootstrap=100,
        tune_c=False,
        seed=7,
    )
    assert np.all(np.isfinite(oof))
    assert coef is not None and np.all(np.isfinite(coef))
    assert metrics.auc > 0.90
    assert metrics.best_c == 0.1

    # Empty inputs return clean zero-fold ProbeMetrics without raising
    empty_m, empty_oof, empty_coef = evaluate_probe_cv(
        np.empty((0, 4), dtype=np.float64),
        np.empty((0,), dtype=int),
        np.empty((0,), dtype=object),
        probe_name="empty_probe",
        n_permutations=10,
    )
    assert empty_m.n_folds == 0
    assert empty_m.n_samples == 0
    assert empty_oof.size == 0
    assert empty_coef is None

    empty_surf = evaluate_surface_corruption_baseline(
        [],
        np.empty((0,), dtype=int),
        np.empty((0,), dtype=object),
        n_permutations=10,
    )
    assert empty_surf.n_folds == 0
    assert empty_surf.n_samples == 0
