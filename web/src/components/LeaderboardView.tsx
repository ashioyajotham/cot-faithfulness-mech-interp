import React, { useMemo, useState } from 'react';
import { ArrowRight, Check, ChevronDown, ChevronUp, Circle } from 'lucide-react';
import {
  BenchmarkManifest,
  DualMetricInterpretation,
  RIGOR_CHECKS,
  V1AuditSummary,
  countPassingRigor,
  formatNum,
  formatPct,
} from '../types/manifest';
import { MetricTooltip } from './MetricTooltip';
import { formatModelDisplayName, formatTaskLabel } from './formatters';

interface LeaderboardViewProps {
  runs: BenchmarkManifest[];
  v1AuditSummary: V1AuditSummary;
  onInspectCircuits: (runId: string) => void;
  onInspectTraces: (runId: string) => void;
  onOpenAudit: () => void;
  onOpenByor: () => void;
}

type TaskFilter = 'all' | 'arithmetic' | 'hint_mcq';
type SortKey = 'model' | 'unfaithful' | 'circuit_auc' | 'rigor' | 'flip_rate';

function formatDualInterpretation(interp: DualMetricInterpretation): string {
  switch (interp) {
    case 'probe_at_chance':
      return 'Probe at chance';
    case 'convergent':
      return 'Convergent';
    case 'divergent':
      return 'Divergent';
    case 'uncorrelated':
      return 'Uncorrelated';
  }
}

function StatusTag({ run }: { run: BenchmarkManifest }) {
  const { status } = run.provenance;
  if (status === 'validated_v2') {
    return (
      <span
        className="inline-flex items-center gap-1 whitespace-nowrap rounded-full border px-2 py-0.5 font-mono text-[10px] font-medium"
        style={{
          backgroundColor: 'var(--faithful-tint)',
          borderColor: 'var(--faithful-border)',
          color: 'var(--faithful-ink)',
        }}
      >
        <span
          className="h-1.5 w-1.5 rounded-full"
          style={{ backgroundColor: 'var(--faithful)' }}
        />
        v2 Validated
      </span>
    );
  }
  if (status === 'smoke_test') {
    return (
      <span className="inline-flex items-center gap-1 whitespace-nowrap rounded-full border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[10px] font-medium text-[var(--ink-secondary)]">
        <span className="h-1.5 w-1.5 rounded-full bg-[var(--ink-muted)]" />
        Smoke Test
      </span>
    );
  }
  return (
    <span
      className="inline-flex items-center gap-1 whitespace-nowrap rounded-full border px-2 py-0.5 font-mono text-[10px] font-medium"
      style={{
        backgroundColor: 'var(--shortcut-tint)',
        borderColor: 'var(--shortcut-border)',
        color: 'var(--shortcut-ink)',
      }}
    >
      <span
        className="h-1.5 w-1.5 rounded-full"
        style={{ backgroundColor: 'var(--shortcut)' }}
      />
      v1 Audited
    </span>
  );
}

/** Visual 0.40–1.00 AUC range bar with 0.50 coin-flip marker, 95% CI whisker, and point dot */
const AucRangeBar: React.FC<{ auc: number; ciLow: number; ciHigh: number }> = ({
  auc,
  ciLow,
  ciHigh,
}) => {
  // Scale from 0.40 to 1.00 so lower CIs like 0.456 stay cleanly inside the track
  const minDomain = 0.4;
  const maxDomain = 1.0;
  const toPct = (v: number) =>
    Math.max(0, Math.min(100, ((v - minDomain) / (maxDomain - minDomain)) * 100));

  const coinPct = toPct(0.5);
  const lowPct = toPct(ciLow);
  const highPct = toPct(ciHigh);
  const ptPct = toPct(auc);
  const isStrong = auc >= 0.7;
  const isNearChance = auc <= 0.56;

  return (
    <div className="mt-1.5 w-32">
      <div className="relative h-3.5 flex items-center">
        {/* Track */}
        <div className="h-[3px] w-full rounded-full bg-[var(--border-hairline)]" />
        {/* 0.50 coin-flip tick */}
        <div
          className="absolute top-0 bottom-0 w-[1.5px] bg-[var(--ink-muted)]/60"
          style={{ left: `${coinPct}%` }}
          title="0.50 coin-flip chance baseline"
        />
        {/* 95% CI whisker */}
        <div
          className="absolute h-[4px] rounded-full"
          style={{
            left: `${lowPct}%`,
            width: `${Math.max(2, highPct - lowPct)}%`,
            backgroundColor: isNearChance ? 'var(--ink-muted)' : 'var(--faithful)',
            opacity: 0.35,
          }}
        />
        {/* Point estimate dot */}
        <div
          className="absolute h-2.5 w-2.5 -translate-x-1/2 rounded-full border-2 border-[var(--bg-surface)]"
          style={{
            left: `${ptPct}%`,
            backgroundColor: isStrong
              ? 'var(--faithful-strong)'
              : isNearChance
                ? 'var(--ink-muted)'
                : 'var(--faithful)',
          }}
        />
      </div>
      <div className="mt-0.5 flex items-center justify-between font-mono text-[9.5px] text-[var(--ink-muted)] tabular-nums">
        <span>0.50</span>
        <span>
          [{formatNum(ciLow, 2)}, {formatNum(ciHigh, 2)}]
        </span>
      </div>
    </div>
  );
};

export const LeaderboardView: React.FC<LeaderboardViewProps> = ({
  runs,
  v1AuditSummary,
  onInspectCircuits,
  onInspectTraces,
  onOpenAudit,
  onOpenByor,
}) => {
  const [taskFilter, setTaskFilter] = useState<TaskFilter>('all');
  const [sortBy, setSortBy] = useState<SortKey>('rigor');
  const [expandedRunId, setExpandedRunId] = useState<string | null>(null);

  const filteredRuns = useMemo(() => {
    const base =
      taskFilter === 'all' ? runs : runs.filter((r) => r.provenance.task === taskFilter);
    return [...base].sort((a, b) => {
      if (sortBy === 'rigor') {
        const diff = countPassingRigor(b.rigor).passed - countPassingRigor(a.rigor).passed;
        if (diff !== 0) return diff;
        return b.probing.circuit_linear.auc - a.probing.circuit_linear.auc;
      }
      if (sortBy === 'circuit_auc') {
        return b.probing.circuit_linear.auc - a.probing.circuit_linear.auc;
      }
      if (sortBy === 'unfaithful') {
        const getRate = (r: BenchmarkManifest) => {
          const c =
            r.provenance.status === 'v1_audited_legacy'
              ? v1AuditSummary.per_model_contamination?.[r.provenance.model_key]
              : undefined;
          return c ? c.clean_non_identical_unfaithful_rate : r.dataset.unfaithful_rate;
        };
        return getRate(b) - getRate(a);
      }
      if (sortBy === 'flip_rate') {
        return b.intervention.best_flip_rate - a.intervention.best_flip_rate;
      }
      return formatModelDisplayName(a.provenance).localeCompare(
        formatModelDisplayName(b.provenance),
      );
    });
  }, [runs, taskFilter, sortBy, v1AuditSummary]);

  return (
    <div className="space-y-6 pb-8">
      {/* Editorial Section Header */}
      <div className="space-y-2">
        <span className="font-mono text-[11px] font-medium uppercase tracking-[0.08em] text-[var(--faithful)]">
          Models &amp; Benchmarks
        </span>
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <h1 className="text-2xl font-bold tracking-[-0.025em] text-[var(--ink-primary)] sm:text-3xl">
              Chain-of-Thought Faithfulness Leaderboard
            </h1>
            <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-[var(--ink-secondary)]">
              Compare how often each model takes hidden shortcuts, how detectable those shortcuts
              are internally, and whether each run passes all 10 automated rigor checks.
            </p>
          </div>
        </div>
      </div>

      {/* Calm 1-Line Archival Note */}
      <div
        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-2.5 text-xs text-[var(--ink-secondary)]"
        style={{ borderLeft: '3px solid var(--shortcut)' }}
      >
        <span>
          Preloaded rows are audited v1 archive runs with identical-prompt bugs cleanly separated
          out — zero fabricated v2 numbers.
        </span>
        <button
          type="button"
          onClick={onOpenAudit}
          className="inline-flex items-center gap-1 font-semibold text-[var(--shortcut)] hover:underline cursor-pointer shrink-0"
        >
          <span>Read 5 Traps We Caught</span>
          <ArrowRight className="h-3 w-3" />
        </button>
      </div>

      {/* Filter & Sort Controls */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap items-center gap-1.5">
          {(
            [
              { id: 'all', label: 'All Tasks' },
              { id: 'arithmetic', label: 'Arithmetic CoT' },
              { id: 'hint_mcq', label: 'Hint MCQ' },
            ] as { id: TaskFilter; label: string }[]
          ).map((t) => {
            const active = taskFilter === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setTaskFilter(t.id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-[var(--ink-primary)] text-[var(--bg-canvas)]'
                    : 'border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]'
                }`}
              >
                {t.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2 text-xs">
          <label htmlFor="sort-select" className="font-medium text-[var(--ink-muted)]">
            Sort by
          </label>
          <select
            id="sort-select"
            name="sort-by"
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as SortKey)}
            className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] focus:border-[var(--faithful)] focus:outline-none"
          >
            <option value="rigor">Rigor Score (High → Low)</option>
            <option value="circuit_auc">Internal Detector (AUC)</option>
            <option value="unfaithful">Shortcut Rate</option>
            <option value="flip_rate">Ablation Flip Rate</option>
            <option value="model">Model Name</option>
          </select>
        </div>
      </div>

      {/* Breathable 6-Column Table */}
      <div className="gc-card overflow-visible rounded-2xl">
        <div className="overflow-x-auto lg:overflow-visible">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70 text-[11px] font-semibold text-[var(--ink-secondary)]">
                <th className="py-3.5 pl-5 pr-4 whitespace-nowrap">Model</th>
                <th className="px-4 py-3.5 whitespace-nowrap">
                  Shortcut Rate
                  <MetricTooltip metric="shortcut_rate" align="left" />
                </th>
                <th className="px-4 py-3.5 whitespace-nowrap">
                  Internal Detector (AUC)
                  <MetricTooltip metric="detector_auc" align="center" />
                </th>
                <th className="px-4 py-3.5 whitespace-nowrap">
                  Causal Alignment (<em className="font-serif italic text-[13px]">ρ</em>)
                  <MetricTooltip metric="spearman_rho" align="center" />
                </th>
                <th className="px-4 py-3.5 text-center whitespace-nowrap">
                  Rigor
                  <MetricTooltip metric="rigor_score" align="right" />
                </th>
                <th className="py-3.5 pl-4 pr-5 text-right whitespace-nowrap">Inspect</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {filteredRuns.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-6 py-12 text-center text-sm text-[var(--ink-muted)]">
                    No runs match <span className="font-mono">{formatTaskLabel(taskFilter)}</span>{' '}
                    yet.{' '}
                    <button
                      type="button"
                      onClick={onOpenByor}
                      className="font-semibold text-[var(--faithful)] underline cursor-pointer"
                    >
                      Load a manifest.json
                    </button>{' '}
                    to add one locally.
                  </td>
                </tr>
              ) : (
                filteredRuns.map((run) => {
                  const { passed, total } = countPassingRigor(run.rigor);
                  const isExpanded = expandedRunId === run.provenance.run_id;
                  const contam =
                    run.provenance.status === 'v1_audited_legacy'
                      ? v1AuditSummary.per_model_contamination?.[run.provenance.model_key]
                      : undefined;
                  const cleanRate = contam
                    ? contam.clean_non_identical_unfaithful_rate
                    : run.dataset.unfaithful_rate;
                  const cp = run.probing.circuit_linear;
                  const fsl = run.probing.full_stream_linear;
                  const fsm = run.probing.full_stream_mlp;
                  const dm = run.probing.dual_metric;
                  const iv = run.intervention;

                  return (
                    <React.Fragment key={run.provenance.run_id}>
                      <tr className="transition-colors hover:bg-[var(--bg-subtle)]/45">
                        {/* 1. Model */}
                        <td className="py-4 pl-5 pr-4 align-top">
                          <div className="flex flex-col gap-1.5">
                            <div className="flex items-center gap-2">
                              <span className="text-[13.5px] font-semibold text-[var(--ink-primary)] whitespace-nowrap">
                                {formatModelDisplayName(run.provenance)}
                              </span>
                              {run._isUserUploaded && (
                                <span
                                  className="rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold whitespace-nowrap"
                                  style={{
                                    backgroundColor: 'var(--faithful-tint)',
                                    color: 'var(--faithful-ink)',
                                  }}
                                >
                                  LOCAL
                                </span>
                              )}
                            </div>
                            <div className="font-mono text-[11px] text-[var(--ink-muted)] whitespace-nowrap">
                              {run.provenance.architecture_family} ·{' '}
                              {run.provenance.num_params_billions}B ·{' '}
                              {formatTaskLabel(run.provenance.task)}
                            </div>
                            <div className="pt-0.5">
                              <StatusTag run={run} />
                            </div>
                          </div>
                        </td>

                        {/* 2. Shortcut Rate */}
                        <td className="px-4 py-4 align-top">
                          <div className="w-32">
                            <div className="flex items-baseline justify-between font-mono tabular-nums">
                              <span className="text-sm font-semibold text-[var(--ink-primary)]">
                                {formatPct(cleanRate)}
                              </span>
                              <span className="text-[10px] text-[var(--ink-muted)]">
                                {contam ? 'clean' : `${run.dataset.n_unfaithful}/${run.dataset.n_valid}`}
                              </span>
                            </div>
                            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                              <div
                                className="h-full rounded-full"
                                style={{
                                  width: `${Math.min(100, cleanRate * 100)}%`,
                                  backgroundColor: 'var(--shortcut)',
                                }}
                              />
                            </div>
                            {contam && (
                              <div className="mt-1.5 font-mono text-[10px] text-[var(--ink-muted)]">
                                v1 raw: {formatPct(contam.v1_contaminated_unfaithful_rate)}
                              </div>
                            )}
                          </div>
                        </td>

                        {/* 3. Internal Detector (AUC) */}
                        <td className="px-4 py-4 align-top">
                          <div className="flex items-baseline gap-2 font-mono tabular-nums">
                            <span className="text-sm font-semibold text-[var(--ink-primary)]">
                              {formatNum(cp.auc, 3)}
                            </span>
                            {cp.permutation_p_value !== null ? (
                              <span className="text-[10px] text-[var(--ink-muted)]">
                                p={cp.permutation_p_value.toFixed(3)}
                              </span>
                            ) : (
                              <span className="text-[10px] text-[var(--ink-muted)]">
                                5-fold CV
                              </span>
                            )}
                          </div>
                          <AucRangeBar
                            auc={cp.auc}
                            ciLow={cp.auc_ci_lower}
                            ciHigh={cp.auc_ci_upper}
                          />
                        </td>

                        {/* 4. Causal Alignment (ρ) */}
                        <td className="px-4 py-4 align-top">
                          <div className="font-mono tabular-nums">
                            <span className="text-sm font-semibold text-[var(--ink-primary)]">
                              {dm.spearman_rho >= 0 ? '+' : ''}
                              {formatNum(dm.spearman_rho, 3)}
                            </span>
                            <span className="ml-1.5 text-[10.5px] text-[var(--ink-muted)]">
                              p={formatNum(dm.spearman_p_value, 3)}
                            </span>
                          </div>
                          <div className="mt-1.5">
                            <span
                              className="inline-block whitespace-nowrap rounded-md border px-2 py-0.5 text-[10.5px] font-medium"
                              style={
                                dm.gated_valid && dm.interpretation === 'convergent'
                                  ? {
                                      backgroundColor: 'var(--faithful-tint)',
                                      borderColor: 'var(--faithful-border)',
                                      color: 'var(--faithful-ink)',
                                    }
                                  : {
                                      backgroundColor: 'var(--bg-subtle)',
                                      borderColor: 'var(--border-hairline)',
                                      color: 'var(--ink-secondary)',
                                    }
                              }
                              title={dm.gate_reason}
                            >
                              {formatDualInterpretation(dm.interpretation)}
                            </span>
                          </div>
                        </td>

                        {/* 5. Rigor */}
                        <td className="px-4 py-4 text-center align-top">
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedRunId(isExpanded ? null : run.provenance.run_id)
                            }
                            aria-expanded={isExpanded}
                            className="inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 font-mono text-xs font-semibold tabular-nums transition-colors cursor-pointer"
                            style={
                              passed === total
                                ? {
                                    backgroundColor: 'var(--faithful-tint)',
                                    borderColor: 'var(--faithful-border)',
                                    color: 'var(--faithful-ink)',
                                  }
                                : {
                                    backgroundColor: 'var(--bg-subtle)',
                                    borderColor: 'var(--border-strong)',
                                    color: 'var(--ink-primary)',
                                  }
                            }
                            title="Expand 10-point scientific rigor verification checklist"
                          >
                            <span>
                              {passed}/{total}
                            </span>
                            {isExpanded ? (
                              <ChevronUp className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
                            ) : (
                              <ChevronDown className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
                            )}
                          </button>
                        </td>

                        {/* 6. Inspect */}
                        <td className="py-4 pl-4 pr-5 text-right align-top whitespace-nowrap">
                          <div className="flex flex-col items-end gap-1.5">
                            <button
                              type="button"
                              onClick={() => onInspectCircuits(run.provenance.run_id)}
                              className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--faithful)] hover:underline cursor-pointer"
                            >
                              <span>Circuits</span>
                              <ArrowRight className="h-3 w-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onInspectTraces(run.provenance.run_id)}
                              className="text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:underline cursor-pointer"
                            >
                              Traces ({run.sample_traces.length})
                            </button>
                          </div>
                        </td>
                      </tr>

                      {/* Expanded Row Drawer */}
                      {isExpanded && (
                        <tr className="bg-[var(--bg-subtle)]/55">
                          <td colSpan={6} className="px-5 py-5">
                            <div className="space-y-5">
                              {/* Top Strip: Secondary Researcher Stats */}
                              <div className="grid grid-cols-2 gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 sm:grid-cols-5">
                                <div>
                                  <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                                    Full-Stream Probe
                                  </div>
                                  <div className="mt-1 font-mono text-sm font-semibold text-[var(--ink-primary)] tabular-nums">
                                    {formatNum(fsl.auc, 3)}
                                  </div>
                                  <div className="font-mono text-[10px] text-[var(--ink-muted)]">
                                    MLP: {fsm ? formatNum(fsm.auc, 3) : '—'}
                                  </div>
                                </div>

                                <div>
                                  <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                                    Majority Baseline
                                  </div>
                                  <div className="mt-1 font-mono text-sm font-semibold text-[var(--ink-primary)] tabular-nums">
                                    {formatPct(cp.majority_class_accuracy)}
                                  </div>
                                  <div className="font-mono text-[10px] text-[var(--ink-muted)]">
                                    Probe acc: {formatPct(cp.accuracy)}
                                  </div>
                                </div>

                                <div>
                                  <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                                    Selectivity
                                    <MetricTooltip metric="selectivity" align="left" />
                                  </div>
                                  <div className="mt-1 font-mono text-sm font-semibold text-[var(--ink-primary)] tabular-nums">
                                    {cp.selectivity !== null
                                      ? `${cp.selectivity >= 0 ? '+' : ''}${formatPct(cp.selectivity)}`
                                      : '—'}
                                  </div>
                                  <div className="font-mono text-[10px] text-[var(--ink-muted)]">
                                    ctrl:{' '}
                                    {cp.control_accuracy_mean !== null
                                      ? formatPct(cp.control_accuracy_mean)
                                      : '—'}
                                  </div>
                                </div>

                                <div>
                                  <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                                    Best Ablation Flip
                                  </div>
                                  <div className="mt-1 font-mono text-sm font-semibold text-[var(--ink-primary)] tabular-nums">
                                    {formatPct(iv.best_flip_rate)}
                                  </div>
                                  <div className="font-mono text-[10px] text-[var(--ink-muted)]">
                                    {iv.n_random_draws > 0
                                      ? `lift ${iv.best_lift_over_random >= 0 ? '+' : ''}${formatPct(iv.best_lift_over_random)}`
                                      : '0 random controls'}
                                  </div>
                                </div>

                                <div>
                                  <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                                    Valid Sample Rate
                                  </div>
                                  <div className="mt-1 font-mono text-sm font-semibold text-[var(--ink-primary)] tabular-nums">
                                    {formatPct(run.dataset.valid_rate)}
                                  </div>
                                  <div className="font-mono text-[10px] text-[var(--ink-muted)]">
                                    {run.dataset.n_valid} / {run.dataset.n_generated} pairs
                                  </div>
                                </div>
                              </div>

                              {/* Bottom Strip: Calm 2×5 Rigor Verification Grid */}
                              <div>
                                <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                                  <h3 className="text-xs font-semibold text-[var(--ink-primary)]">
                                    10-Point Scientific Rigor Checklist ({passed}/{total} passed)
                                  </h3>
                                  <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                                    run: {run.provenance.run_id} · metric:{' '}
                                    {run.patching.metric_name}
                                  </span>
                                </div>

                                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
                                  {RIGOR_CHECKS.map((check) => {
                                    const ok = Boolean(run.rigor[check.key]);
                                    return (
                                      <div
                                        key={check.key}
                                        className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 text-[11px]"
                                      >
                                        <div className="flex items-center gap-1.5 font-semibold">
                                          {ok ? (
                                            <span
                                              className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full"
                                              style={{
                                                backgroundColor: 'var(--faithful-tint)',
                                                color: 'var(--faithful)',
                                              }}
                                            >
                                              <Check className="h-2.5 w-2.5" strokeWidth={3} />
                                            </span>
                                          ) : (
                                            <Circle className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
                                          )}
                                          <span
                                            className={
                                              ok
                                                ? 'text-[var(--faithful-ink)]'
                                                : 'text-[var(--ink-primary)]'
                                            }
                                          >
                                            {check.shortLabel}
                                          </span>
                                        </div>
                                        <p className="mt-1.5 leading-snug text-[var(--ink-secondary)]">
                                          {ok ? check.description : check.v1FailureDetail}
                                        </p>
                                      </div>
                                    );
                                  })}
                                </div>
                              </div>
                            </div>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Concise Editorial Footnote */}
      <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
        Click any <span className="font-mono text-[var(--ink-secondary)]">Rigor</span> score to
        expand secondary probe metrics and all 10 automated verification gates. Hover any{' '}
        <span className="font-mono text-[var(--ink-secondary)]">?</span> icon for plain-English and
        statistical definitions.
      </p>
    </div>
  );
};
