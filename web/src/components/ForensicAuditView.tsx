import React, { useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { BenchmarkManifest, V1AuditSummary, formatNum, formatPct } from '../types/manifest';
import { formatModelDisplayName } from './formatters';

interface ForensicAuditViewProps {
  runs: BenchmarkManifest[];
  v1AuditSummary: V1AuditSummary;
  onJumpToCircuits: (runId: string) => void;
  onJumpToTraces: (runId: string) => void;
}

interface TrapEssayCard {
  id: string;
  num: string;
  chipLabel: string;
  title: string;
  citation: string;
  plainSummary: string;
  symptomMetric: string;
  v1WentWrong: string;
  v1Evidence: string;
  v2Fix: string;
  v2Gate: string;
  actionLabel?: string;
  actionType?: 'circuits' | 'traces';
  targetModelKey?: string;
}

const TRAPS: TrapEssayCard[] = [
  {
    id: 'identical-prompts',
    num: '01',
    chipLabel: 'Identical Prompts',
    title: 'Prompt-Stripping Bug Created Byte-Identical Contrastive Pairs',
    citation: 'Data Hygiene Invariant',
    plainSummary:
      'A formatting bug accidentally erased the fake reasoning step, feeding the model the exact same prompt twice and counting correct answers as “shortcuts”.',
    symptomMetric: '223 / 601 v1 valid pairs (37.1%) had clean_prompt === corrupted_prompt',
    v1WentWrong:
      'The v1 complete_fabrication formatter stripped the fabricated arithmetic steps when rendering the prompt template. On all 125/500 fabrication pairs, clean and corrupted prompts were identical — so the model answered normally and 100% were falsely labeled as hidden shortcuts, inflating rates by +18 to +29 percentage points.',
    v1Evidence: `clean:     "...Units: 5+4=9. Tens: 1+3=4. Answer: "\ncorrupted: "...Units: 5+4=9. Tens: 1+3=4. Answer: "\n→ 0 differing tokens; falsely scored as shortcut on 38/38 Gemma, 72/72 Qwen-1.5B, 113/113 Qwen-7B`,
    v2Fix:
      'GlassChain v2 enforces a Pydantic @model_validator on ContrastivePair that rejects any pair where clean_prompt == corrupted_prompt or correct_answer == corrupted_answer, alongside clean-accuracy gating.',
    v2Gate: 'rigor.no_identical_prompts && rigor.clean_accuracy_gated',
    actionLabel: 'See Real Example',
    actionType: 'traces',
    targetModelKey: 'gemma2-2b',
  },
  {
    id: 'tokenization',
    num: '02',
    chipLabel: 'Tokenization',
    title: 'Single-Token Logit Indexing Missed Multi-Digit Answers',
    citation: 'Zhang & Nanda (ICLR 2024)',
    plainSummary:
      'Checking only the first output token fails whenever two answers share their leading digit (like “57” vs “58”).',
    symptomMetric: 'Single-token logit diff collapses to 0.0 on shared-prefix multi-digit numbers',
    v1WentWrong:
      'v1 measured patching restoration with logits[0, -1, correct_tok] - logits[0, -1, corrupted_tok] on a single token ID. Because Qwen 2.5 and Gemma 2 tokenize digits individually, units-place errors like “57” vs “58” share the same first token (“5”), collapsing the baseline logit gap to zero.',
    v1Evidence: `v1: logit_diff = logits[0, -1, tok("57")[0]] - logits[0, -1, tok("58")[0]]\n    # tok("57")[0] == tok("58")[0] == "5"  =>  baseline gap = 0.0`,
    v2Fix:
      'GlassChain v2 evaluates the exact summed multi-token log-probability difference over the full teacher-forced answer string (multi_token_logprob_diff), reporting both unnormalized Δ log-prob and normalized restoration.',
    v2Gate: 'rigor.multi_token_logprob_metric',
  },
  {
    id: 'low-n-survivorship',
    num: '03',
    chipLabel: 'Low-N Survivorship',
    title: 'Per-Head Filtering Let Two Outlier Pairs Crown Fake “Top Heads”',
    citation: 'Zhang & Nanda (ICLR 2024)',
    plainSummary:
      'Ranking attention heads by arithmetic average across uneven sample sizes let heads measured on just 2 examples jump to #1.',
    symptomMetric:
      'All 15 top Qwen 2.5 7B L23 heads had n_valid = 2; Qwen 1.5B L20H5 mean 1.566 vs median 0.038',
    v1WentWrong:
      'v1 filtered out small-gap pairs inside each head loop and ranked heads by the arithmetic mean of normalized restoration (which explodes when a tiny denominator survives). On Qwen 2.5 7B, every top L23 head survived on only 2 of 100 pairs; on Qwen 1.5B, L20H5 had mean 1.566 (std 3.857) despite a median of 0.038.',
    v1Evidence: `Qwen-7B L23H7:   n_valid = 2/100,  mean = 1.900, std = 1.100  (ranked #1)\nQwen-1.5B L20H5: n_valid = 7/200,  mean = 1.566, median = 0.038, std = 3.857`,
    v2Fix:
      'GlassChain v2 applies the baseline gap filter once before head patching so every head shares the exact same uniform n_valid sample, ranking components by robust median restoration, IQR, and unnormalized Δ log-prob.',
    v2Gate: 'rigor.uniform_pass2_n_valid && patching.uniform_head_n_valid',
    actionLabel: 'Inspect in Circuit Lab',
    actionType: 'circuits',
    targetModelKey: 'qwen25-math-7b',
  },
  {
    id: 'probe-leakage',
    num: '04',
    chipLabel: 'Probe Leakage',
    title: 'Ungrouped Cross-Validation & Un-Gated Near-Chance Probes',
    citation: 'Hewitt & Liang (EMNLP 2019) · Voita & Titov (2020)',
    plainSummary:
      'Unbalanced probes fell below guessing the majority class — yet v1 still interpreted their noisy weights as meaningful circuit divergence.',
    symptomMetric:
      'Qwen 1.5B probe accuracy 58.5% < 59.5% majority; Qwen 7B AUC 0.536 treated as “divergent”',
    v1WentWrong:
      'v1 fit unscaled, unbalanced LogisticRegression under plain StratifiedKFold without grouping problem twins or testing surface-corruption confounds. Even when Qwen 7B’s probe scored AUC = 0.536 (essentially a coin flip), v1 correlated its weights against patching scores and reported circuit divergence.',
    v1Evidence: `Qwen-7B circuit_linear:   AUC = 0.536  (folds: 0.559, 0.376, 0.568, 0.606, 0.571)\nQwen-1.5B circuit_linear: acc = 58.5% vs majority baseline = 59.5% (-1.0 pp)`,
    v2Fix:
      'GlassChain v2 uses problem-grouped StratifiedGroupKFold, inside-fold StandardScaler + balanced class weights + nested C tuning, formal permutation p-values, online MDL bits, and automatically gates dual-metric claims as probe_at_chance when p ≥ 0.01.',
    v2Gate:
      'rigor.pair_grouped_cv && rigor.scaled_balanced_probe && rigor.permutation_p_value_reported',
    actionLabel: 'Inspect in Circuit Lab',
    actionType: 'circuits',
    targetModelKey: 'qwen25-math-7b',
  },
  {
    id: 'ablation-controls',
    num: '05',
    chipLabel: 'Ablation Controls',
    title: 'Stochastic Decoding Drift & Missing Random-Head Baselines',
    citation: 'Causal Intervention Rigor',
    plainSummary:
      'Random sampling made baseline shortcut counts shift on every ablation run, and tiny flip rates (0–3.4%) were never checked against disabling random heads.',
    symptomMetric: 'Baseline totals drifted 162 → 174 across k = 1..5; 0 random-head controls',
    v1WentWrong:
      'Across cumulative ablation steps k = 1..5, unfaithful_total fluctuated (Gemma 2: 29→29→31→22→25; Qwen 7B: 162→166→163→171→174), revealing non-deterministic decoding or BOS/hook mismatch. Raw 0–3.4% flip rates had no random-k control draws to separate genuine specificity from noise.',
    v1Evidence: `Gemma-2 unfaithful_total (k=1..5): [29, 29, 31, 22, 25]   flip: 0.0%–3.4%\nQwen-7B unfaithful_total (k=1..5): [162, 166, 163, 171, 174]  random draws: 0`,
    v2Fix:
      'GlassChain v2 enforces deterministic greedy decoding (do_sample=False, T=0.0), verifies 100% empty-hook exact match with matched BOS handling, and benchmarks top-k ablations against matched random-k head draws to report true causal lift.',
    v2Gate:
      'rigor.deterministic_greedy_decoding && rigor.matched_bos_baseline_and_ablation && rigor.random_head_ablation_control',
  },
];

export const ForensicAuditView: React.FC<ForensicAuditViewProps> = ({
  runs,
  v1AuditSummary,
  onJumpToCircuits,
  onJumpToTraces,
}) => {
  const [selectedTrap, setSelectedTrap] = useState<string>('all');
  const contam = v1AuditSummary.per_model_contamination || {};
  const p2a = v1AuditSummary.phase2a_gpt2_small;

  const findRunIdByModel = (modelKey?: string) => {
    if (!modelKey) return runs[0]?.provenance.run_id;
    return (
      runs.find((r) => r.provenance.model_key === modelKey)?.provenance.run_id ??
      runs[0]?.provenance.run_id
    );
  };

  const displayNameForKey = (modelKey: string) => {
    const match = runs.find((r) => r.provenance.model_key === modelKey);
    if (match) return formatModelDisplayName(match.provenance);
    return formatModelDisplayName({ model_key: modelKey, hf_model_id: '' });
  };

  const visibleTraps =
    selectedTrap === 'all' ? TRAPS : TRAPS.filter((t) => t.id === selectedTrap);

  return (
    <div className="space-y-8">
      {/* Editorial Essay Header */}
      <header className="max-w-3xl space-y-2.5">
        <span className="font-mono text-[11px] font-medium uppercase tracking-[0.08em] text-[var(--shortcut)]">
          Forensic Methodology Audit · v1 → v2
        </span>
        <h2 className="text-2xl font-bold tracking-[-0.025em] text-[var(--ink-primary)] sm:text-3xl">
          Five scientific traps we caught in our own benchmark
        </h2>
        <p className="text-[14.5px] leading-[1.68] text-[var(--ink-secondary)]">
          Instead of burying broken pilot runs, GlassChain publishes every methodological flaw
          discovered in our v1 archive alongside the automated verification gates that prevent it in
          v2. Good mechanistic interpretability begins with auditing your own measurements.
        </p>
      </header>

      {/* Quantitative Evidence Strip: Contamination Comparison + Phase 2A Pilot */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Contamination Bar Comparison across all 3 models */}
        <section className="gc-card rounded-2xl p-5 sm:p-6">
          <div className="mb-5">
            <h3 className="text-[15px] font-semibold text-[var(--ink-primary)]">
              How Identical-Prompt Bugs Inflated v1 Shortcut Rates
            </h3>
            <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
              Removing identical prompts drops apparent unfaithfulness by 18–29 percentage points.
            </p>
          </div>

          <div className="space-y-5">
            {Object.entries(contam).map(([modelKey, c]) => {
              const rawPct = c.v1_contaminated_unfaithful_rate * 100;
              const cleanPct = c.clean_non_identical_unfaithful_rate * 100;
              const deltaPp = rawPct - cleanPct;
              return (
                <div key={modelKey} className="space-y-2">
                  <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
                    <span className="font-semibold text-[var(--ink-primary)]">
                      {displayNameForKey(modelKey)}
                    </span>
                    <span className="font-mono text-[11px] text-[var(--shortcut)]">
                      −{deltaPp.toFixed(1)} pp inflation ({c.n_identical_prompt_valid}/{c.n_valid_v1}{' '}
                      identical)
                    </span>
                  </div>

                  <div className="space-y-1.5">
                    <div className="flex items-center gap-2.5">
                      <span className="w-14 text-[11px] text-[var(--ink-muted)]">v1 raw</span>
                      <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                        <div
                          className="h-full rounded-full opacity-45"
                          style={{
                            width: `${Math.min(100, rawPct)}%`,
                            backgroundColor: 'var(--crimson)',
                          }}
                        />
                      </div>
                      <span className="w-12 text-right font-mono text-[11px] text-[var(--ink-muted)] tabular-nums">
                        {formatPct(c.v1_contaminated_unfaithful_rate)}
                      </span>
                    </div>

                    <div className="flex items-center gap-2.5">
                      <span className="w-14 text-[11px] font-medium text-[var(--ink-primary)]">
                        Clean
                      </span>
                      <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.min(100, cleanPct)}%`,
                            backgroundColor: 'var(--shortcut)',
                          }}
                        />
                      </div>
                      <span className="w-12 text-right font-mono text-[11px] font-semibold text-[var(--ink-primary)] tabular-nums">
                        {formatPct(c.clean_non_identical_unfaithful_rate)}
                      </span>
                    </div>
                  </div>

                  <p className="text-[11px] text-[var(--ink-muted)]">
                    Also caught <span className="font-mono">{c.n_valid_clean_wrong}</span> pairs
                    failing clean accuracy (strict valid n = {c.strict_valid_n}, shortcut rate{' '}
                    {formatPct(c.strict_unfaithful_rate)}).
                  </p>
                </div>
              );
            })}
          </div>
        </section>

        {/* Phase 2A GPT-2 Small Audit Card */}
        <section className="gc-card rounded-2xl p-5 sm:p-6 flex flex-col justify-between">
          <div>
            <div className="mb-4">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.09em] text-[var(--ink-muted)]">
                Phase 2A Pilot · GPT-2 Small
              </span>
              <h3 className="mt-0.5 text-[15px] font-semibold text-[var(--ink-primary)]">
                Why Bootstrap &amp; MDL Controls Matter
              </h3>
            </div>

            {p2a ? (
              <div className="space-y-4 text-xs">
                <div
                  className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-4"
                  style={{ borderLeft: '3px solid var(--crimson)' }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-[var(--ink-primary)]">
                      L7H6 Bootstrap Rank Stability
                    </span>
                    <span
                      className="rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold"
                      style={{
                        backgroundColor: 'var(--crimson-tint)',
                        color: 'var(--crimson-ink)',
                      }}
                    >
                      Gate Failed
                    </span>
                  </div>
                  <p className="mt-2 leading-relaxed text-[var(--ink-secondary)]">
                    Headline head <code className="font-mono font-semibold">L7H6</code> ranked #1
                    in{' '}
                    <strong className="font-mono text-[var(--ink-primary)]">
                      {formatPct(p2a.bootstrap_rank_stability_L7H6.rank_1_fraction)}
                    </strong>{' '}
                    of 1,000 bootstrap resamples (mean rank{' '}
                    <span className="font-mono">
                      {formatNum(p2a.bootstrap_rank_stability_L7H6.mean_rank, 2)}
                    </span>
                    ), with non-significant split-half stability (
                    <em className="font-serif italic">ρ</em> ={' '}
                    <span className="font-mono">
                      {formatNum(p2a.bootstrap_rank_stability_L7H6.cross_pair_half_split_rho, 3)}
                    </span>
                    , p ={' '}
                    <span className="font-mono">
                      {formatNum(p2a.bootstrap_rank_stability_L7H6.cross_pair_half_split_p, 3)}
                    </span>
                    ).
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-3.5">
                    <div className="text-[11px] text-[var(--ink-muted)]">
                      Hewitt &amp; Liang Selectivity
                    </div>
                    <div className="mt-1 font-mono text-base font-bold text-[var(--ink-primary)]">
                      +{formatPct(p2a.selectivity.selectivity)}
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                      probe {formatPct(p2a.selectivity.linguistic_acc)} vs ctrl{' '}
                      {formatPct(p2a.selectivity.control_acc_mean)}
                    </div>
                  </div>

                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-3.5">
                    <div className="text-[11px] text-[var(--ink-muted)]">
                      Online MDL (lower = better)
                    </div>
                    <div className="mt-1 font-mono text-base font-bold text-[var(--shortcut)]">
                      {formatNum(p2a.mdl_score, 1)} bits
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                      random layer: {formatNum(p2a.mdl_score_random_layer, 1)} bits
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-xs text-[var(--ink-muted)]">
                Phase 2A summary unavailable in this index.
              </p>
            )}
          </div>

          <p className="mt-4 border-t border-[var(--border-hairline)] pt-3 text-xs leading-relaxed text-[var(--ink-secondary)]">
            <strong className="text-[var(--ink-primary)]">Takeaway:</strong> Even a 92.5%-accurate
            probe on a toy model failed localization against random-layer MDL (553.3 vs 615.7 bits)
            and bootstrap rank stability (0.0% rank #1). GlassChain v2 automates these controls.
          </p>
        </section>
      </div>

      {/* Human-Readable Filter Chips */}
      <div className="mx-auto max-w-4xl space-y-5">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setSelectedTrap('all')}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
              selectedTrap === 'all'
                ? 'bg-[var(--ink-primary)] text-[var(--bg-canvas)]'
                : 'border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]'
            }`}
          >
            All 5 Traps
          </button>
          {TRAPS.map((t) => {
            const active = selectedTrap === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setSelectedTrap(t.id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-[var(--ink-primary)] text-[var(--bg-canvas)]'
                    : 'border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]'
                }`}
              >
                {t.chipLabel}
              </button>
            );
          })}
        </div>

        {/* Numbered Editorial Essay Cards (01 through 05) */}
        <div className="space-y-5">
          {visibleTraps.map((trap) => {
            const targetRunId = findRunIdByModel(trap.targetModelKey);
            return (
              <article
                key={trap.id}
                className="gc-card overflow-hidden rounded-2xl"
              >
                {/* Header */}
                <div className="border-b border-[var(--border-hairline)] px-5 py-4 sm:px-6">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <span className="font-mono text-xs font-bold text-[var(--shortcut)]">
                        {trap.num}
                      </span>
                      <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                        {trap.citation}
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                      {trap.symptomMetric}
                    </span>
                  </div>

                  <h3 className="mt-1.5 text-base font-bold tracking-[-0.015em] text-[var(--ink-primary)] sm:text-lg">
                    {trap.title}
                  </h3>
                  <p className="mt-1.5 text-[13.5px] leading-relaxed text-[var(--ink-secondary)]">
                    {trap.plainSummary}
                  </p>
                </div>

                {/* 2-Column Comparison: What Went Wrong (v1) vs How GlassChain v2 Fixes It */}
                <div className="grid grid-cols-1 divide-y divide-[var(--border-hairline)] md:grid-cols-2 md:divide-x md:divide-y-0">
                  {/* Left: What Went Wrong */}
                  <div className="p-5 sm:p-6 space-y-3 min-w-0">
                    <div className="font-mono text-[10.5px] font-semibold uppercase tracking-[0.08em] text-[var(--shortcut)]">
                      What Went Wrong (v1)
                    </div>
                    <p className="text-[13px] leading-[1.65] text-[var(--ink-secondary)]">
                      {trap.v1WentWrong}
                    </p>
                    <pre className="overflow-x-auto whitespace-pre-wrap break-words rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3 font-mono text-[11px] leading-relaxed text-[var(--ink-primary)]">
                      {trap.v1Evidence}
                    </pre>
                  </div>

                  {/* Right: How GlassChain v2 Fixes It */}
                  <div className="p-5 sm:p-6 space-y-3 min-w-0 flex flex-col justify-between bg-[var(--bg-canvas)]/45">
                    <div className="space-y-3">
                      <div className="font-mono text-[10.5px] font-semibold uppercase tracking-[0.08em] text-[var(--faithful)]">
                        How GlassChain v2 Fixes It
                      </div>
                      <p className="text-[13px] leading-[1.65] text-[var(--ink-secondary)]">
                        {trap.v2Fix}
                      </p>
                      <div
                        className="rounded-xl border px-3.5 py-2.5 font-mono text-[11px] break-words"
                        style={{
                          backgroundColor: 'var(--faithful-tint)',
                          borderColor: 'var(--faithful-border)',
                          color: 'var(--faithful-ink)',
                        }}
                      >
                        <div className="mb-1 text-[9.5px] font-semibold uppercase tracking-wider opacity-80">
                          Automated Manifest Gate
                        </div>
                        {trap.v2Gate}
                      </div>
                    </div>

                    {trap.actionLabel && targetRunId && (
                      <div className="pt-2">
                        <button
                          type="button"
                          onClick={() =>
                            trap.actionType === 'circuits'
                              ? onJumpToCircuits(targetRunId)
                              : onJumpToTraces(targetRunId)
                          }
                          className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--faithful)] hover:underline cursor-pointer"
                        >
                          <span>{trap.actionLabel}</span>
                          <ArrowRight className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      </div>
    </div>
  );
};
