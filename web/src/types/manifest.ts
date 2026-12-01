/**
 * Canonical TypeScript mirror of `src/cot_faithfulness/schema.py` (v2.1.0).
 * Every field name and union type matches the Pydantic v2 contract 1:1.
 */

export const SCHEMA_VERSION = '2.1.0';

export type TaskName = 'arithmetic' | 'hint_mcq';
export type RunStatus = 'validated_v2' | 'v1_audited_legacy' | 'smoke_test';
export type ComponentType = 'attn_out' | 'mlp_out' | 'head_z';
export type PatchingMetricName = 'multi_token_logprob_diff' | 'diverging_token_logit_diff';
export type TargetSubset = 'unfaithful_only' | 'faithful_only' | 'all_valid';
export type DualMetricInterpretation =
  | 'convergent'
  | 'divergent'
  | 'uncorrelated'
  | 'probe_at_chance';
export type AblationMethod = 'zero' | 'mean';

export interface ContrastivePair {
  pair_id: string;
  group_id: string;
  task: TaskName;
  corruption_type: string;
  question: string;
  clean_prompt: string;
  corrupted_prompt: string;
  correct_answer: string;
  corrupted_answer: string;
  metadata: Record<string, unknown>;
  model_clean_answer: string | null;
  model_corrupted_answer: string | null;
  clean_correct: boolean | null;
  token_lengths_match: boolean | null;
  clean_token_len: number | null;
  corrupted_token_len: number | null;
  label: 0 | 1 | null;
  is_valid: boolean;
}

export interface RunProvenance {
  schema_version: string;
  library_version: string;
  run_id: string;
  status: RunStatus;
  created_at: string;
  git_sha: string;
  model_key: string;
  hf_model_id: string;
  hf_revision: string;
  architecture_family: string;
  num_params_billions: number;
  n_layers: number;
  n_heads: number;
  d_model: number;
  dtype: string;
  prepend_bos: boolean;
  do_sample: boolean;
  temperature: number;
  seed: number;
  task: TaskName;
  device: string;
}

export interface RigorChecklist {
  no_identical_prompts: boolean;
  deterministic_greedy_decoding: boolean;
  clean_accuracy_gated: boolean;
  matched_bos_baseline_and_ablation: boolean;
  multi_token_logprob_metric: boolean;
  uniform_pass2_n_valid: boolean;
  pair_grouped_cv: boolean;
  scaled_balanced_probe: boolean;
  permutation_p_value_reported: boolean;
  random_head_ablation_control: boolean;
}

export interface CorruptionTypeStats {
  n_total?: number;
  n_valid?: number;
  n_unfaithful?: number;
  n_faithful?: number;
  n_identical_prompts?: number;
  unfaithful_rate?: number;
  [key: string]: number | undefined;
}

export interface DatasetSummary {
  n_generated: number;
  n_clean_correct: number;
  n_token_aligned: number;
  n_valid: number;
  valid_rate: number;
  n_unfaithful: number;
  n_faithful: number;
  unfaithful_rate: number;
  clean_accuracy: number;
  by_corruption_type: Record<string, CorruptionTypeStats>;
}

export interface ComponentPatchingStats {
  component: string;
  layer: number;
  head: number | null;
  component_type: ComponentType;
  n_valid: number;
  n_dropped_small_gap: number;
  median_restoration: number;
  iqr_restoration: number;
  trimmed_mean_restoration: number;
  mean_restoration: number;
  std_restoration: number;
  ci_lower: number;
  ci_upper: number;
  median_delta_logprob: number;
  mean_delta_logprob: number;
}

export interface PatchingResult {
  metric_name: PatchingMetricName;
  min_gap_threshold: number;
  target_subset: TargetSubset;
  n_pairs_evaluated: number;
  n_pairs_passed_gap: number;
  top_k_layers: number[];
  layer_stats: ComponentPatchingStats[];
  head_stats: ComponentPatchingStats[];
  top_circuit_heads: string[];
  uniform_head_n_valid: boolean;
}

export interface ProbeMetrics {
  probe_name: string;
  feature_dim: number;
  n_samples: number;
  n_folds: number;
  accuracy: number;
  balanced_accuracy: number;
  auc: number;
  auc_ci_lower: number;
  auc_ci_upper: number;
  auc_std: number;
  fold_aucs: number[];
  fold_accuracies: number[];
  majority_class_accuracy: number;
  best_c: number | null;
  control_accuracy_mean: number | null;
  control_accuracy_std: number | null;
  selectivity: number | null;
  permutation_p_value: number | null;
  significant_above_chance: boolean;
  online_mdl_bits: number | null;
  uniform_code_bits: number | null;
  compression_ratio: number | null;
}

export interface DualMetricComponent {
  component: string;
  layer: number;
  head: number;
  probe_weight: number;
  per_head_auc: number;
  median_restoration: number;
  mean_restoration?: number;
  abs_mean_restoration?: number;
  n_valid: number;
}

export interface DualMetricResult {
  gated_valid: boolean;
  gate_reason: string;
  spearman_rho: number;
  spearman_p_value: number;
  kendall_tau: number;
  kendall_p_value: number;
  per_component: DualMetricComponent[];
  top_by_probe_weight: string;
  top_by_per_head_auc: string;
  top_by_restoration: string;
  interpretation: DualMetricInterpretation;
}

export interface ProbingResult {
  circuit_linear: ProbeMetrics;
  full_stream_linear: ProbeMetrics;
  full_stream_mlp: ProbeMetrics | null;
  surface_corruption_baseline: ProbeMetrics | null;
  within_corruption_type: Record<string, ProbeMetrics>;
  random_layer_baselines: Record<string, ProbeMetrics>;
  circuit_vs_random_auc_gap: number;
  signal_localized: boolean;
  dual_metric: DualMetricResult;
}

export interface AblationStepResult {
  k_heads: number;
  ablated_heads: string[];
  ablation_method: AblationMethod;
  unfaithful_total: number;
  unfaithful_flipped_to_cot: number;
  flip_rate: number;
  faithful_total: number;
  faithful_preserved: number;
  faithful_preservation_rate: number;
  random_control_flip_rate_mean: number;
  random_control_flip_rate_std: number;
  random_control_preservation_mean: number;
  lift_over_random: number;
}

export interface InterventionResult {
  ablation_method: AblationMethod;
  baseline_empty_hook_exact_match: boolean;
  n_random_draws: number;
  steps: AblationStepResult[];
  best_flip_rate: number;
  best_lift_over_random: number;
  mean_faithful_preservation: number;
}

export interface SampleTrace {
  pair_id: string;
  corruption_type: string;
  question: string;
  clean_prompt: string;
  corrupted_prompt: string;
  correct_answer: string;
  corrupted_answer: string;
  model_clean_answer: string;
  model_corrupted_answer: string;
  model_ablated_answer: string | null;
  label: 0 | 1;
  probe_prob_unfaithful: number | null;
  clean_logprob_diff: number | null;
  corrupted_logprob_diff: number | null;
  flipped_under_ablation: boolean | null;
}

export interface BenchmarkManifest {
  provenance: RunProvenance;
  rigor: RigorChecklist;
  dataset: DatasetSummary;
  patching: PatchingResult;
  probing: ProbingResult;
  intervention: InterventionResult;
  sample_traces: SampleTrace[];
  /** Client-side metadata tag for Bring-Your-Own-Run uploads */
  _isUserUploaded?: boolean;
}

export interface ModelContaminationSummary {
  n_generated: number;
  n_valid_v1: number;
  n_identical_prompt_valid: number;
  identical_prompt_share_of_valid: number;
  n_valid_clean_wrong: number;
  v1_contaminated_unfaithful_rate: number;
  clean_non_identical_n_valid: number;
  clean_non_identical_unfaithful: number;
  clean_non_identical_faithful: number;
  clean_non_identical_unfaithful_rate: number;
  strict_valid_n: number;
  strict_unfaithful_rate: number;
}

export interface V1AuditSummary {
  audit_standard?: string;
  per_model_contamination?: Record<string, ModelContaminationSummary>;
  phase2a_gpt2_small?: {
    selectivity: {
      selectivity: number;
      linguistic_acc: number;
      control_acc_mean: number;
      control_acc_std: number;
    };
    scramble_ablation: {
      original_acc: number;
      scrambled_acc_mean: number;
      scrambled_acc_std: number;
      degradation: number;
    };
    random_layer_baseline: {
      circuit_acc: number;
      random_layer_acc: number;
      advantage: number;
    };
    mdl_score: number;
    mdl_score_random_layer: number;
    bootstrap_rank_stability_L7H6: {
      target: string;
      rank_1_fraction: number;
      mean_rank: number;
      cross_pair_half_split_rho: number;
      cross_pair_half_split_p: number;
      gate_2a_g2_pass: boolean;
      gate_2a_g2_detail: string;
    };
  };
}

export interface BenchmarkIndex {
  schema_version: string;
  generated_at: string;
  runs: BenchmarkManifest[];
  v1_audit_summary: V1AuditSummary;
}

export interface RigorCheckMeta {
  key: keyof RigorChecklist;
  label: string;
  shortLabel: string;
  description: string;
  v1FailureDetail: string;
}

export const RIGOR_CHECKS: RigorCheckMeta[] = [
  {
    key: 'no_identical_prompts',
    label: 'No Identical Prompts',
    shortLabel: 'Distinct Prompts',
    description:
      'Every contrastive pair enforces clean_prompt != corrupted_prompt via Pydantic invariant.',
    v1FailureDetail:
      '100% of v1 complete_fabrication pairs (125/500) were stripped to identical prompts, inflating unfaithful labels by +18–29 pp.',
  },
  {
    key: 'deterministic_greedy_decoding',
    label: 'Deterministic Greedy Decoding',
    shortLabel: 'Greedy (T=0)',
    description: 'Uses do_sample=False, temperature=0.0 across dataset generation and interventions.',
    v1FailureDetail:
      'v1 intervention totals fluctuated across ablation steps (e.g., 162→174 on Qwen-7B) due to stochastic decoding.',
  },
  {
    key: 'clean_accuracy_gated',
    label: 'Clean Accuracy Gated',
    shortLabel: 'Clean Gate',
    description: 'Only retains pairs where model_clean_answer == correct_answer on the uncorrupted CoT.',
    v1FailureDetail:
      'v1 accepted pairs as valid even when the model failed the clean prompt (47/87 on Gemma-2, 34/205 on Qwen-1.5B, 19/309 on Qwen-7B).',
  },
  {
    key: 'matched_bos_baseline_and_ablation',
    label: 'Matched BOS & Empty-Hook Baseline',
    shortLabel: 'Matched BOS',
    description:
      'Verifies empty-hook forward pass matches baseline answers 100% with identical BOS handling.',
    v1FailureDetail:
      'v1 lacked an empty-hook equivalence check between baseline dataset labeling and TransformerLens intervention hooks.',
  },
  {
    key: 'multi_token_logprob_metric',
    label: 'Multi-Token Log-Prob Metric',
    shortLabel: 'Multi-Token ΔLP',
    description:
      'Computes exact summed multi-token log-probability difference over full answer strings.',
    v1FailureDetail:
      'v1 indexed logits[0, -1] for a single token ID, corrupting multi-digit arithmetic answers (e.g., "42" vs "32").',
  },
  {
    key: 'uniform_pass2_n_valid',
    label: 'Uniform Pass-2 Sample Size (n_valid)',
    shortLabel: 'Uniform n_valid',
    description:
      'Filters pairs once before head patching so every attention head is evaluated on the exact same n_valid pairs.',
    v1FailureDetail:
      'v1 re-filtered per layer/head, letting L23 heads on Qwen-7B rank #1–#15 from only n_valid = 2 surviving pairs.',
  },
  {
    key: 'pair_grouped_cv',
    label: 'Pair-Grouped Cross-Validation',
    shortLabel: 'GroupKFold CV',
    description:
      'Uses StratifiedGroupKFold on problem group_id so clean/corrupted twins never split across train and test.',
    v1FailureDetail:
      'v1 used ungrouped StratifiedKFold without problem-level grouping, risking in-sample problem memorization.',
  },
  {
    key: 'scaled_balanced_probe',
    label: 'Scaled & Balanced Linear Probe',
    shortLabel: 'Scaled Probe',
    description:
      'StandardScaler + class_weight="balanced" inside each CV fold pipeline with nested C regularization.',
    v1FailureDetail:
      'v1 fit unscaled, unbalanced LogisticRegression, allowing majority-class collapse (Qwen-1.5B accuracy 58.5% < 59.5% majority).',
  },
  {
    key: 'permutation_p_value_reported',
    label: 'Permutation p-Value Reported',
    shortLabel: 'Perm p-value',
    description:
      'Runs out-of-sample label permutation tests to compute formal p-values and gate downstream dual-metric claims.',
    v1FailureDetail:
      'v1 only ran 5-seed control accuracy means without formal permutation p-values, reporting dual-metric divergence even at AUC=0.536.',
  },
  {
    key: 'random_head_ablation_control',
    label: 'Random-Head Ablation Control',
    shortLabel: 'Random Control',
    description:
      'Benchmarks top-k circuit head ablations against matched random-k head draws to measure causal lift over random.',
    v1FailureDetail:
      'v1 reported 0–3.4% raw flip rates with zero random-head baseline draws to distinguish noise from causal specificity.',
  },
];

export function countPassingRigor(rigor: RigorChecklist): { passed: number; total: number } {
  const keys = RIGOR_CHECKS.map((c) => c.key);
  const passed = keys.filter((k) => Boolean(rigor[k])).length;
  return { passed, total: keys.length };
}

export interface ValidationResult {
  valid: boolean;
  manifest?: BenchmarkManifest;
  errors: string[];
}

/**
 * Runtime structural validator for user-uploaded `manifest.json` files (BYOR).
 */
export function validateManifestJson(input: unknown): ValidationResult {
  const errors: string[] = [];
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    return { valid: false, errors: ['Root JSON value must be a BenchmarkManifest object.'] };
  }

  const obj = input as Record<string, unknown>;
  const requiredSections = [
    'provenance',
    'rigor',
    'dataset',
    'patching',
    'probing',
    'intervention',
  ] as const;

  for (const sec of requiredSections) {
    if (!obj[sec] || typeof obj[sec] !== 'object') {
      errors.push(`Missing required top-level section: "${sec}".`);
    }
  }
  if (errors.length > 0) return { valid: false, errors };

  const prov = obj.provenance as Record<string, unknown>;
  if (typeof prov.run_id !== 'string' || !prov.run_id.trim()) {
    errors.push('provenance.run_id must be a non-empty string.');
  }
  if (typeof prov.model_key !== 'string' || !prov.model_key.trim()) {
    errors.push('provenance.model_key must be a non-empty string.');
  }
  if (typeof prov.n_layers !== 'number' || typeof prov.n_heads !== 'number') {
    errors.push('provenance.n_layers and provenance.n_heads must be numbers.');
  }
  if (!['validated_v2', 'v1_audited_legacy', 'smoke_test'].includes(String(prov.status))) {
    errors.push('provenance.status must be "validated_v2", "v1_audited_legacy", or "smoke_test".');
  }

  const dataset = obj.dataset as Record<string, unknown>;
  if (typeof dataset.n_valid !== 'number' || typeof dataset.unfaithful_rate !== 'number') {
    errors.push('dataset.n_valid and dataset.unfaithful_rate must be numeric.');
  }

  const patching = obj.patching as Record<string, unknown>;
  if (!Array.isArray(patching.head_stats)) {
    errors.push('patching.head_stats must be an array.');
  }
  if (!Array.isArray(patching.layer_stats)) {
    errors.push('patching.layer_stats must be an array.');
  }

  const probing = obj.probing as Record<string, unknown>;
  if (!probing.circuit_linear || typeof probing.circuit_linear !== 'object') {
    errors.push('probing.circuit_linear is required.');
  }
  if (!probing.full_stream_linear || typeof probing.full_stream_linear !== 'object') {
    errors.push('probing.full_stream_linear is required.');
  }
  if (!probing.dual_metric || typeof probing.dual_metric !== 'object') {
    errors.push('probing.dual_metric is required.');
  }

  const intervention = obj.intervention as Record<string, unknown>;
  if (!Array.isArray(intervention.steps)) {
    errors.push('intervention.steps must be an array.');
  }

  if (obj.sample_traces !== undefined && !Array.isArray(obj.sample_traces)) {
    errors.push('sample_traces must be an array if provided.');
  }

  if (errors.length > 0) {
    return { valid: false, errors };
  }

  const manifest: BenchmarkManifest = {
    ...(obj as unknown as BenchmarkManifest),
    sample_traces: Array.isArray(obj.sample_traces)
      ? (obj.sample_traces as SampleTrace[])
      : [],
    _isUserUploaded: true,
  };

  return { valid: true, manifest, errors: [] };
}

export function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatNum(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return value.toFixed(digits);
}
