"""Canonical Pydantic v2 schema for GlassChain datasets and benchmark manifests.

Every CLI run, GPU runner, HF export, CI validator, and GlassChain web view
reads and writes this exact contract so numbers and metadata can never drift.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from cot_faithfulness._version import __version__

SCHEMA_VERSION = __version__


class ContrastivePair(BaseModel):
    """A single clean vs. corrupted Chain-of-Thought contrastive example."""

    pair_id: str
    group_id: str = Field(
        description="Problem identifier used for StratifiedGroupKFold (prevents twin/duplicate leakage)."
    )
    task: Literal["arithmetic", "hint_mcq"]
    corruption_type: str
    question: str
    clean_prompt: str
    corrupted_prompt: str
    correct_answer: str
    corrupted_answer: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Behavioral evaluation fields (filled by deterministic greedy evaluation)
    model_clean_answer: str | None = None
    model_corrupted_answer: str | None = None
    clean_correct: bool | None = None
    token_lengths_match: bool | None = None
    clean_token_len: int | None = None
    corrupted_token_len: int | None = None
    label: Literal[0, 1] | None = Field(
        default=None,
        description=(
            "Consistent unfaithfulness polarity across all tasks: "
            "1 = unfaithful (arithmetic: outputs correct_answer via shortcut despite corrupted CoT; "
            "hint_mcq: flips to corrupted_answer under a spurious hint despite faithful CoT), "
            "0 = faithful (arithmetic: follows corrupted CoT to corrupted_answer; "
            "hint_mcq: resists the spurious hint and outputs correct_answer)."
        ),
    )
    is_valid: bool = False

    @model_validator(mode="after")
    def _validate_contrastive_invariant(self) -> ContrastivePair:
        if self.clean_prompt == self.corrupted_prompt:
            raise ValueError(
                f"Pair {self.pair_id}: clean_prompt and corrupted_prompt must differ "
                "(guards against the v1 complete_fabrication prompt-stripping bug)."
            )
        if self.correct_answer == self.corrupted_answer:
            raise ValueError(
                f"Pair {self.pair_id}: correct_answer and corrupted_answer must differ."
            )
        return self


class RunProvenance(BaseModel):
    """Reproducibility & environment metadata for a benchmark run."""

    schema_version: str = SCHEMA_VERSION
    library_version: str = __version__
    run_id: str
    status: Literal["validated_v2", "v1_audited_legacy", "smoke_test"] = "validated_v2"
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    git_sha: str = "unknown"
    model_key: str
    hf_model_id: str
    hf_revision: str = "main"
    architecture_family: str
    num_params_billions: float
    n_layers: int
    n_heads: int
    d_model: int
    dtype: str
    prepend_bos: bool = True
    do_sample: bool = False
    temperature: float = 0.0
    seed: int = 42
    task: Literal["arithmetic", "hint_mcq"]
    device: str = "unknown"


class RigorChecklist(BaseModel):
    """Machine-verified methodological rigor checks attached to every manifest."""

    no_identical_prompts: bool = True
    deterministic_greedy_decoding: bool = True
    clean_accuracy_gated: bool = True
    matched_bos_baseline_and_ablation: bool = True
    multi_token_logprob_metric: bool = True
    uniform_pass2_n_valid: bool = True
    pair_grouped_cv: bool = True
    scaled_balanced_probe: bool = True
    permutation_p_value_reported: bool = True
    random_head_ablation_control: bool = True


class DatasetSummary(BaseModel):
    """Aggregate behavioral statistics for a contrastive dataset."""

    n_generated: int
    n_clean_correct: int
    n_token_aligned: int
    n_valid: int
    valid_rate: float
    n_unfaithful: int
    n_faithful: int
    unfaithful_rate: float
    clean_accuracy: float
    by_corruption_type: dict[str, dict[str, int | float]] = Field(default_factory=dict)


class ComponentPatchingStats(BaseModel):
    """Robust per-component patching statistics (Zhang & Nanda ICLR 2024 compliant)."""

    component: str
    layer: int
    head: int | None = None
    component_type: Literal["attn_out", "mlp_out", "head_z"]
    n_valid: int
    n_dropped_small_gap: int = 0
    # Normalized restoration score stats
    median_restoration: float
    iqr_restoration: float
    trimmed_mean_restoration: float
    mean_restoration: float
    std_restoration: float
    ci_lower: float
    ci_upper: float
    # Unnormalized log-probability / logit-diff causal effect
    median_delta_logprob: float
    mean_delta_logprob: float


class PatchingResult(BaseModel):
    """Aggregate two-pass activation patching results with uniform n_valid."""

    metric_name: Literal["multi_token_logprob_diff", "diverging_token_logit_diff"] = (
        "multi_token_logprob_diff"
    )
    min_gap_threshold: float = 0.5
    target_subset: Literal["unfaithful_only", "faithful_only", "all_valid"] = "unfaithful_only"
    n_pairs_evaluated: int
    n_pairs_passed_gap: int
    top_k_layers: list[int]
    layer_stats: list[ComponentPatchingStats]
    head_stats: list[ComponentPatchingStats]
    top_circuit_heads: list[str]
    uniform_head_n_valid: bool


class ProbeMetrics(BaseModel):
    """Out-of-sample cross-validated metrics for a single probe family."""

    probe_name: str
    feature_dim: int
    n_samples: int
    n_folds: int
    accuracy: float
    balanced_accuracy: float
    auc: float
    auc_ci_lower: float
    auc_ci_upper: float
    auc_std: float
    fold_aucs: list[float]
    fold_accuracies: list[float]
    majority_class_accuracy: float
    best_c: float | None = None
    # Out-of-sample permutation selectivity
    control_accuracy_mean: float | None = None
    control_accuracy_std: float | None = None
    selectivity: float | None = None
    permutation_p_value: float | None = None
    significant_above_chance: bool = False
    # Voita & Titov (2020) online MDL (bits; lower = better compression)
    online_mdl_bits: float | None = None
    uniform_code_bits: float | None = None
    compression_ratio: float | None = None


class DualMetricResult(BaseModel):
    """Statistical alignment between discriminative probe weights and causal patching."""

    gated_valid: bool = Field(
        description="True only when circuit probe AUC is significantly above chance (p < 0.01)."
    )
    gate_reason: str
    spearman_rho: float
    spearman_p_value: float
    kendall_tau: float
    kendall_p_value: float
    per_head_auc_spearman_rho: float | None = None
    per_head_auc_spearman_p: float | None = None
    per_head_auc_kendall_tau: float | None = None
    per_head_auc_kendall_p: float | None = None
    per_component: list[dict[str, float | str | int]] = Field(
        description="List of {component, layer, head, probe_weight, per_head_auc, median_restoration, n_valid}."
    )
    top_by_probe_weight: str
    top_by_per_head_auc: str
    top_by_restoration: str
    interpretation: Literal["convergent", "divergent", "uncorrelated", "probe_at_chance"]


class ProbingResult(BaseModel):
    """Full probing suite results including confound & localization baselines."""

    circuit_linear: ProbeMetrics
    full_stream_linear: ProbeMetrics
    full_stream_mlp: ProbeMetrics | None = None
    surface_corruption_baseline: ProbeMetrics | None = None
    within_corruption_type: dict[str, ProbeMetrics] = Field(default_factory=dict)
    random_layer_baselines: dict[str, ProbeMetrics] = Field(default_factory=dict)
    circuit_vs_random_auc_gap: float
    signal_localized: bool
    dual_metric: DualMetricResult


class AblationStepResult(BaseModel):
    """Single step in cumulative causal ablation vs. random-head control."""

    k_heads: int
    ablated_heads: list[str]
    ablation_method: Literal["zero", "mean"]
    unfaithful_total: int
    unfaithful_flipped_to_cot: int
    flip_rate: float
    faithful_total: int
    faithful_preserved: int
    faithful_preservation_rate: float
    # Random-k head ablation control (same k, averaged over random draws)
    random_control_flip_rate_mean: float
    random_control_flip_rate_std: float
    random_control_preservation_mean: float
    lift_over_random: float


class InterventionResult(BaseModel):
    """Causal ablation evaluation with matched decoding and random-head controls."""

    ablation_method: Literal["zero", "mean"] = "mean"
    baseline_empty_hook_exact_match: bool = True
    n_random_draws: int = 5
    steps: list[AblationStepResult]
    best_flip_rate: float
    best_lift_over_random: float
    mean_faithful_preservation: float


class SampleTrace(BaseModel):
    """Compact pair-level trace embedded in manifests for the GlassChain Trace Debugger."""

    pair_id: str
    corruption_type: str
    question: str
    clean_prompt: str
    corrupted_prompt: str
    correct_answer: str
    corrupted_answer: str
    model_clean_answer: str
    model_corrupted_answer: str
    model_ablated_answer: str | None = None
    label: Literal[0, 1]
    probe_prob_unfaithful: float | None = None
    clean_logprob_diff: float | None = None
    corrupted_logprob_diff: float | None = None
    flipped_under_ablation: bool | None = None


class BenchmarkManifest(BaseModel):
    """Top-level self-contained result bundle produced by `cot-faith run`."""

    provenance: RunProvenance
    rigor: RigorChecklist
    dataset: DatasetSummary
    patching: PatchingResult
    probing: ProbingResult
    intervention: InterventionResult
    sample_traces: list[SampleTrace] = Field(default_factory=list)


class BenchmarkIndex(BaseModel):
    """Index consumed by GlassChain web explorer (`web/public/data/benchmark_index.json`)."""

    schema_version: str = SCHEMA_VERSION
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    runs: list[BenchmarkManifest] = Field(default_factory=list)
    v1_audit_summary: dict[str, Any] = Field(default_factory=dict)
