"""Causal intervention modules (cumulative head ablation and random controls)."""

from __future__ import annotations

from cot_faithfulness.interventions.ablation import (
    build_ablation_hooks,
    collect_ablated_answers,
    compute_head_means,
    run_cumulative_ablation,
)

__all__ = [
    "build_ablation_hooks",
    "collect_ablated_answers",
    "compute_head_means",
    "run_cumulative_ablation",
]
