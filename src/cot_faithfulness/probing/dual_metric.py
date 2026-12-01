"""Dual-metric alignment between discriminative probe weights and causal patching.

Fixes v1 dual-metric bugs:
- Gates statistical interpretation on `circuit_probe_metrics.significant_above_chance`
  (never claims "divergent" or "convergent" when the probe is at chance!).
- Computes BOTH standardized joint probe weights (`mean(|coef|)` on `StandardScaler`-
  normalized features) AND collinearity-free standalone per-head CV AUC.
- Reports exact Spearman rho and Kendall tau with p-values for BOTH joint probe
  weights and collinearity-free `per_head_auc`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr

from cot_faithfulness.probing.probes import evaluate_probe_cv
from cot_faithfulness.schema import (
    ComponentPatchingStats,
    DualMetricResult,
    ProbeMetrics,
)


def _safe_rank_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Return `(spearman_rho, spearman_p, kendall_tau, kendall_p)` safely for constant inputs."""
    if x.size < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0, 1.0, 0.0, 1.0
    sp = spearmanr(x, y)
    kt = kendalltau(x, y)
    rho = float(sp.statistic) if np.isfinite(sp.statistic) else 0.0
    sp_p = float(sp.pvalue) if np.isfinite(sp.pvalue) else 1.0
    tau = float(kt.statistic) if np.isfinite(kt.statistic) else 0.0
    kt_p = float(kt.pvalue) if np.isfinite(kt.pvalue) else 1.0
    return rho, sp_p, tau, kt_p


def compute_dual_metric_alignment(
    head_activations_by_name: dict[str, np.ndarray],
    y: np.ndarray,
    groups: Sequence[str] | np.ndarray,
    head_patching_stats: Sequence[ComponentPatchingStats],
    circuit_probe_metrics: ProbeMetrics,
    n_splits: int = 5,
    seed: int = 42,
    joint_mean_abs_coef: np.ndarray | None = None,
) -> DualMetricResult:
    """Compare discriminative per-head probe importance against causal patching restoration.

    If `joint_mean_abs_coef` is provided and matches the concatenated feature dimension
    of the overlapping heads in `head_activations_by_name`, it is reused directly to
    avoid redundantly refitting the joint linear probe.
    """
    stats_by_name = {s.component: s for s in head_patching_stats}
    ordered_heads = [
        name for name in head_activations_by_name if name in stats_by_name
    ]

    if not ordered_heads or len(y) == 0:
        return DualMetricResult(
            gated_valid=False,
            gate_reason="No overlapping heads or valid samples for dual-metric alignment.",
            spearman_rho=0.0,
            spearman_p_value=1.0,
            kendall_tau=0.0,
            kendall_p_value=1.0,
            per_head_auc_spearman_rho=0.0,
            per_head_auc_spearman_p=1.0,
            per_head_auc_kendall_tau=0.0,
            per_head_auc_kendall_p=1.0,
            per_component=[],
            top_by_probe_weight="",
            top_by_per_head_auc="",
            top_by_restoration="",
            interpretation="probe_at_chance",
        )

    # Concatenate head features in fixed order to obtain standardized joint probe weights
    slices: list[tuple[str, int, int]] = []
    blocks: list[np.ndarray] = []
    offset = 0
    for name in ordered_heads:
        arr = np.asarray(head_activations_by_name[name], dtype=np.float64)
        dim = int(arr.shape[1]) if arr.ndim == 2 else 0
        slices.append((name, offset, offset + dim))
        if dim > 0:
            blocks.append(arr)
        offset += dim

    joint_abs_coef: np.ndarray | None = None
    if (
        joint_mean_abs_coef is not None
        and np.asarray(joint_mean_abs_coef).ndim == 1
        and int(np.asarray(joint_mean_abs_coef).shape[0]) == offset
    ):
        joint_abs_coef = np.asarray(joint_mean_abs_coef, dtype=np.float64)
    elif blocks and offset > 0:
        X_joint = np.concatenate(blocks, axis=1)
        best_c = circuit_probe_metrics.best_c if circuit_probe_metrics.best_c is not None else 0.1
        _, _, joint_abs_coef = evaluate_probe_cv(
            X_joint,
            y,
            groups,
            probe_name="dual_metric_joint_weights",
            model_type="linear",
            c_grid=(best_c,),
            n_splits=n_splits,
            n_permutations=0,
            n_bootstrap=0,
            compute_mdl=False,
            tune_c=False,
            seed=seed,
        )

    per_component: list[dict[str, float | str | int]] = []
    probe_weights: list[float] = []
    per_head_aucs: list[float] = []
    abs_restorations: list[float] = []

    for idx, (name, start, end) in enumerate(slices):
        stat = stats_by_name[name]
        if joint_abs_coef is not None and end > start:
            w = float(np.mean(joint_abs_coef[start:end]))
        else:
            w = 0.0

        # Collinearity-free standalone per-head CV AUC
        head_metrics, _, _ = evaluate_probe_cv(
            head_activations_by_name[name],
            y,
            groups,
            probe_name=f"standalone_{name}",
            model_type="linear",
            c_grid=(0.01, 0.1, 1.0),
            n_splits=n_splits,
            n_permutations=0,
            n_bootstrap=0,
            compute_mdl=False,
            seed=seed + 500 + idx,
        )

        per_component.append(
            {
                "component": name,
                "layer": int(stat.layer),
                "head": int(stat.head) if stat.head is not None else -1,
                "probe_weight": w,
                "per_head_auc": float(head_metrics.auc),
                "median_restoration": float(stat.median_restoration),
                "n_valid": int(stat.n_valid),
            }
        )
        probe_weights.append(w)
        per_head_aucs.append(float(head_metrics.auc))
        abs_restorations.append(abs(float(stat.median_restoration)))

    rest_arr = np.asarray(abs_restorations, dtype=np.float64)
    rho, sp_p, tau, kt_p = _safe_rank_corr(
        np.asarray(probe_weights, dtype=np.float64),
        rest_arr,
    )
    auc_rho, auc_sp_p, auc_tau, auc_kt_p = _safe_rank_corr(
        np.asarray(per_head_aucs, dtype=np.float64),
        rest_arr,
    )

    top_by_weight = str(max(per_component, key=lambda r: float(r["probe_weight"]))["component"])
    top_by_auc = str(max(per_component, key=lambda r: float(r["per_head_auc"]))["component"])
    top_by_rest = str(
        max(per_component, key=lambda r: abs(float(r["median_restoration"])))["component"]
    )

    perm_p = circuit_probe_metrics.permutation_p_value
    perm_p_str = f"{perm_p:.4f}" if perm_p is not None else "n/a"

    if not circuit_probe_metrics.significant_above_chance:
        gated_valid = False
        gate_reason = (
            f"Circuit probe is not significantly above chance "
            f"(AUC={circuit_probe_metrics.auc:.3f}, perm_p={perm_p_str}); "
            "rank correlation is gated as invalid."
        )
        interpretation = "probe_at_chance"
    else:
        gated_valid = True
        gate_reason = (
            f"Circuit probe significantly exceeds chance "
            f"(AUC={circuit_probe_metrics.auc:.3f}, perm_p={perm_p_str})."
        )
        if sp_p < 0.05 and rho > 0:
            interpretation = "convergent"
        elif sp_p < 0.05 and rho < 0:
            interpretation = "divergent"
        else:
            interpretation = "uncorrelated"

    return DualMetricResult(
        gated_valid=gated_valid,
        gate_reason=gate_reason,
        spearman_rho=rho,
        spearman_p_value=sp_p,
        kendall_tau=tau,
        kendall_p_value=kt_p,
        per_head_auc_spearman_rho=auc_rho,
        per_head_auc_spearman_p=auc_sp_p,
        per_head_auc_kendall_tau=auc_tau,
        per_head_auc_kendall_p=auc_kt_p,
        per_component=per_component,
        top_by_probe_weight=top_by_weight,
        top_by_per_head_auc=top_by_auc,
        top_by_restoration=top_by_rest,
        interpretation=interpretation,
    )
