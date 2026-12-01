"""Activation patching hooks, multi-token metrics, and two-pass global sweeps."""

from __future__ import annotations

from cot_faithfulness.patching.hooks import (
    attn_out_hook_name,
    format_head_name,
    head_z_hook_name,
    make_attn_out_patch_hook,
    make_head_patch_hook,
    make_mean_ablation_hook,
    make_mlp_patch_hook,
    make_zero_ablation_hook,
    mlp_out_hook_name,
    parse_head_name,
    resid_post_hook_name,
)
from cot_faithfulness.patching.metrics import (
    compute_multi_token_logprob_diff,
    compute_restoration,
    format_answer_continuation,
    summarize_component_scores,
)
from cot_faithfulness.patching.sweep import (
    compute_pair_logprob_diffs,
    extract_probing_activations,
    run_ablation_localization,
    run_two_pass_patching,
)

__all__ = [
    "attn_out_hook_name",
    "compute_multi_token_logprob_diff",
    "compute_pair_logprob_diffs",
    "compute_restoration",
    "extract_probing_activations",
    "format_answer_continuation",
    "format_head_name",
    "head_z_hook_name",
    "make_attn_out_patch_hook",
    "make_head_patch_hook",
    "make_mean_ablation_hook",
    "make_mlp_patch_hook",
    "make_zero_ablation_hook",
    "mlp_out_hook_name",
    "parse_head_name",
    "resid_post_hook_name",
    "run_ablation_localization",
    "run_two_pass_patching",
    "summarize_component_scores",
]
