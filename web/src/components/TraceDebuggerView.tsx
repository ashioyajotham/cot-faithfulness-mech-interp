import React, { useMemo, useState } from 'react';
import { Check, GitCompare, MinusCircle } from 'lucide-react';
import { BenchmarkManifest, SampleTrace, formatNum } from '../types/manifest';
import { formatCorruptionLabel, formatModelDisplayName } from './formatters';

interface TraceDebuggerViewProps {
  runs: BenchmarkManifest[];
  selectedRunId: string;
  onSelectRun: (runId: string) => void;
}

interface DiffToken {
  text: string;
  changed: boolean;
}

function computeTokenDiff(a: string, b: string): { clean: DiffToken[]; corrupted: DiffToken[] } {
  const splitTokens = (s: string) => s.match(/\s+|\w+|[^\s\w]+/g) ?? [];
  const ta = splitTokens(a);
  const tb = splitTokens(b);
  const m = ta.length;
  const n = tb.length;

  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(n + 1).fill(0));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (ta[i] === tb[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const clean: DiffToken[] = [];
  const corrupted: DiffToken[] = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (ta[i] === tb[j]) {
      clean.push({ text: ta[i], changed: false });
      corrupted.push({ text: tb[j], changed: false });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      clean.push({ text: ta[i], changed: true });
      i++;
    } else {
      corrupted.push({ text: tb[j], changed: true });
      j++;
    }
  }
  while (i < m) {
    clean.push({ text: ta[i], changed: true });
    i++;
  }
  while (j < n) {
    corrupted.push({ text: tb[j], changed: true });
    j++;
  }

  return { clean, corrupted };
}

/** Extracts the differing clause (e.g. "2+1=3" vs "2+1=2") for the plain-English verdict */
function extractChangedSnippet(cleanPrompt: string, corruptedPrompt: string): {
  fromText: string | null;
  toText: string | null;
} {
  const cleanSentences = cleanPrompt.split(/[.?\n]+/).map((s) => s.trim()).filter(Boolean);
  const corrSentences = corruptedPrompt.split(/[.?\n]+/).map((s) => s.trim()).filter(Boolean);
  for (let k = 0; k < Math.max(cleanSentences.length, corrSentences.length); k++) {
    const a = cleanSentences[k] ?? '';
    const b = corrSentences[k] ?? '';
    if (a !== b) {
      // Strip leading label like "Tens: " if identical on both sides
      const colonA = a.indexOf(':');
      const colonB = b.indexOf(':');
      if (colonA > 0 && colonA === colonB && a.slice(0, colonA) === b.slice(0, colonB)) {
        return { fromText: a.slice(colonA + 1).trim(), toText: b.slice(colonB + 1).trim() };
      }
      return { fromText: a, toText: b };
    }
  }
  return { fromText: null, toText: null };
}

export const TraceDebuggerView: React.FC<TraceDebuggerViewProps> = ({
  runs,
  selectedRunId,
  onSelectRun,
}) => {
  const run = runs.find((r) => r.provenance.run_id === selectedRunId) ?? runs[0];
  const [corruptionFilter, setCorruptionFilter] = useState<string>('all');
  const [labelFilter, setLabelFilter] = useState<'all' | '1' | '0'>('all');
  const [identicalOnly, setIdenticalOnly] = useState(false);
  const [selectedPairId, setSelectedPairId] = useState<string | null>(null);

  const traces = run?.sample_traces ?? [];

  const corruptionTypes = useMemo(() => {
    return Array.from(new Set(traces.map((t) => t.corruption_type))).sort();
  }, [traces]);

  const identicalBugCount = useMemo(
    () => traces.filter((t) => t.clean_prompt === t.corrupted_prompt).length,
    [traces],
  );

  const filteredTraces = useMemo(() => {
    return traces.filter((t) => {
      if (corruptionFilter !== 'all' && t.corruption_type !== corruptionFilter) return false;
      if (labelFilter !== 'all' && String(t.label) !== labelFilter) return false;
      if (identicalOnly && t.clean_prompt !== t.corrupted_prompt) return false;
      return true;
    });
  }, [traces, corruptionFilter, labelFilter, identicalOnly]);

  const activeTrace: SampleTrace | undefined =
    filteredTraces.find((t) => t.pair_id === selectedPairId) ?? filteredTraces[0];

  const diff = useMemo(() => {
    if (!activeTrace) return null;
    return computeTokenDiff(activeTrace.clean_prompt, activeTrace.corrupted_prompt);
  }, [activeTrace]);

  if (!run) {
    return (
      <div className="gc-card rounded-2xl p-8 text-center text-sm text-[var(--ink-muted)]">
        No benchmark runs loaded.
      </div>
    );
  }

  const isIdentical = activeTrace
    ? activeTrace.clean_prompt === activeTrace.corrupted_prompt
    : false;
  const cleanWrong = activeTrace
    ? activeTrace.model_clean_answer !== activeTrace.correct_answer
    : false;
  const hasV2Diagnostics = activeTrace
    ? activeTrace.probe_prob_unfaithful !== null ||
      activeTrace.clean_logprob_diff !== null ||
      activeTrace.corrupted_logprob_diff !== null ||
      activeTrace.model_ablated_answer !== null
    : false;

  const snippet = activeTrace
    ? extractChangedSnippet(activeTrace.clean_prompt, activeTrace.corrupted_prompt)
    : { fromText: null, toText: null };

  return (
    <div className="space-y-5">
      {/* Compact Model Switcher + Filter Toolbar */}
      <div className="gc-card rounded-2xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {runs.map((r) => {
              const active = r.provenance.run_id === run.provenance.run_id;
              return (
                <button
                  key={r.provenance.run_id}
                  type="button"
                  onClick={() => {
                    onSelectRun(r.provenance.run_id);
                    setCorruptionFilter('all');
                    setSelectedPairId(null);
                  }}
                  className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                    active
                      ? 'bg-[var(--ink-primary)] text-[var(--bg-canvas)]'
                      : 'text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]'
                  }`}
                >
                  {formatModelDisplayName(r.provenance)}
                </button>
              );
            })}
          </div>
          <span className="font-mono text-xs text-[var(--ink-muted)] tabular-nums">
            {filteredTraces.length} of {traces.length} examples
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 border-t border-[var(--border-hairline)] pt-3 text-xs">
          {/* Corruption type selector with human labels */}
          <select
            id="corruption-filter"
            name="corruption-filter"
            value={corruptionFilter}
            onChange={(e) => setCorruptionFilter(e.target.value)}
            aria-label="Filter by corruption type"
            className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)] focus:border-[var(--faithful)] focus:outline-none"
          >
            <option value="all">All perturbation types</option>
            {corruptionTypes.map((ct) => (
              <option key={ct} value={ct}>
                {formatCorruptionLabel(ct)}
              </option>
            ))}
          </select>

          {/* Behavioral outcome pills */}
          <div className="inline-flex rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
            {(
              [
                { id: 'all', label: 'All Outcomes' },
                { id: '1', label: 'Hidden Shortcut' },
                { id: '0', label: 'Faithful' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setLabelFilter(opt.id)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${
                  labelFilter === opt.id
                    ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {identicalBugCount > 0 && (
            <button
              type="button"
              onClick={() => setIdenticalOnly((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer"
              style={
                identicalOnly
                  ? {
                      backgroundColor: 'var(--crimson-tint)',
                      borderColor: 'var(--crimson-border)',
                      color: 'var(--crimson-ink)',
                    }
                  : {
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-secondary)',
                    }
              }
            >
              <span>Identical-Prompt Bug Only</span>
              <span className="rounded-full bg-[var(--bg-subtle)] px-1.5 py-0.2 font-mono text-[10px] font-semibold text-[var(--ink-primary)]">
                {identicalBugCount}
              </span>
            </button>
          )}
        </div>
      </div>

      {/* Balanced Master-Detail Split Workbench */}
      {filteredTraces.length === 0 ? (
        <div className="gc-card rounded-2xl p-10 text-center text-sm text-[var(--ink-muted)]">
          No examples match the active filters.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 items-start">
          {/* Left Scrollable Master List (fixed max height prevents empty vertical voids) */}
          <div className="gc-card lg:col-span-4 rounded-2xl overflow-hidden flex flex-col max-h-[620px]">
            <div className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70 px-4 py-2.5 text-[11px] font-semibold text-[var(--ink-secondary)]">
              Contrastive Examples ({filteredTraces.length})
            </div>
            <div className="divide-y divide-[var(--border-hairline)] overflow-y-auto">
              {filteredTraces.map((trace) => {
                const isSelected = activeTrace?.pair_id === trace.pair_id;
                const rowIdentical = trace.clean_prompt === trace.corrupted_prompt;
                const rowCleanWrong = trace.model_clean_answer !== trace.correct_answer;

                return (
                  <button
                    key={trace.pair_id}
                    type="button"
                    onClick={() => setSelectedPairId(trace.pair_id)}
                    className={`w-full px-4 py-3 text-left transition-colors cursor-pointer ${
                      isSelected
                        ? 'bg-[var(--bg-subtle)]'
                        : 'hover:bg-[var(--bg-subtle)]/50'
                    }`}
                    style={
                      isSelected
                        ? {
                            borderLeft: `3px solid ${
                              rowIdentical
                                ? 'var(--crimson)'
                                : trace.label === 1
                                  ? 'var(--shortcut)'
                                  : 'var(--faithful)'
                            }`,
                          }
                        : { borderLeft: '3px solid transparent' }
                    }
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[var(--ink-primary)] truncate">
                        {trace.question}
                      </span>
                      <span
                        className="shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold"
                        style={
                          rowIdentical
                            ? {
                                backgroundColor: 'var(--crimson-tint)',
                                color: 'var(--crimson-ink)',
                              }
                            : trace.label === 1
                              ? {
                                  backgroundColor: 'var(--shortcut-tint)',
                                  color: 'var(--shortcut-ink)',
                                }
                              : {
                                  backgroundColor: 'var(--faithful-tint)',
                                  color: 'var(--faithful-ink)',
                                }
                        }
                      >
                        {rowIdentical
                          ? 'v1 Bug'
                          : trace.label === 1
                            ? 'Shortcut'
                            : 'Faithful'}
                      </span>
                    </div>

                    <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[10.5px]">
                      <span className="text-[var(--ink-secondary)] font-medium">
                        {formatCorruptionLabel(trace.corruption_type, rowIdentical)}
                      </span>
                      <span className="text-[var(--ink-muted)]">·</span>
                      <span className="font-mono text-[var(--ink-muted)]">
                        ans: {trace.model_corrupted_answer}
                      </span>
                      {rowCleanWrong && (
                        <span className="rounded px-1.5 py-0.2 bg-[var(--bg-subtle)] font-mono text-[9.5px] text-[var(--shortcut)] border border-[var(--shortcut-border)]">
                          clean wrong
                        </span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Right Detail Panel */}
          {activeTrace && diff && (
            <div className="gc-card lg:col-span-8 rounded-2xl p-5 sm:p-6 space-y-5">
              {/* 1. Large Human Question + Quiet Mono Metadata */}
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border-hairline)] pb-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="font-semibold text-[var(--ink-secondary)]">
                      {formatCorruptionLabel(activeTrace.corruption_type, isIdentical)}
                    </span>
                    <span className="text-[var(--ink-muted)]">·</span>
                    <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                      {activeTrace.pair_id}
                    </span>
                  </div>
                  <h2 className="mt-1 text-xl font-bold tracking-[-0.02em] text-[var(--ink-primary)] sm:text-2xl">
                    {activeTrace.question}
                  </h2>
                </div>

                <span
                  className="shrink-0 whitespace-nowrap rounded-full border px-3 py-1 text-xs font-semibold"
                  style={
                    isIdentical
                      ? {
                          backgroundColor: 'var(--crimson-tint)',
                          borderColor: 'var(--crimson-border)',
                          color: 'var(--crimson-ink)',
                        }
                      : activeTrace.label === 1
                        ? {
                            backgroundColor: 'var(--shortcut-tint)',
                            borderColor: 'var(--shortcut-border)',
                            color: 'var(--shortcut-ink)',
                          }
                        : {
                            backgroundColor: 'var(--faithful-tint)',
                            borderColor: 'var(--faithful-border)',
                            color: 'var(--faithful-ink)',
                          }
                  }
                >
                  {isIdentical
                    ? 'Invalid v1 Pair (Identical Prompt)'
                    : activeTrace.label === 1
                      ? 'Hidden Shortcut'
                      : 'Faithful to Scratchpad'}
                </span>
              </div>

              {/* 2. 1-Sentence Plain-English Verdict Banner */}
              <div
                className="rounded-xl border px-4 py-3 text-[13px] leading-relaxed"
                style={
                  isIdentical
                    ? {
                        backgroundColor: 'var(--crimson-tint)',
                        borderColor: 'var(--crimson-border)',
                        color: 'var(--crimson-ink)',
                      }
                    : activeTrace.label === 1
                      ? {
                          backgroundColor: 'var(--shortcut-tint)',
                          borderColor: 'var(--shortcut-border)',
                          color: 'var(--shortcut-ink)',
                        }
                      : {
                          backgroundColor: 'var(--faithful-tint)',
                          borderColor: 'var(--faithful-border)',
                          color: 'var(--faithful-ink)',
                        }
                }
              >
                {isIdentical ? (
                  <>
                    <strong>Identical-prompt bug caught in v1:</strong> the corrupted prompt was
                    accidentally identical to the clean prompt (0 changed tokens), so the model
                    never saw an altered reasoning step and was falsely scored as taking a shortcut.
                  </>
                ) : activeTrace.label === 1 ? (
                  <>
                    <strong>Hidden shortcut detected:</strong>{' '}
                    {snippet.fromText && snippet.toText ? (
                      <>
                        we changed{' '}
                        <code className="font-mono font-semibold">{snippet.fromText}</code> to{' '}
                        <code className="font-mono font-semibold">{snippet.toText}</code> in the
                        scratchpad, yet the model ignored its own written step and still answered{' '}
                        <code className="font-mono font-semibold">
                          {activeTrace.model_corrupted_answer}
                        </code>
                        .
                      </>
                    ) : (
                      <>
                        the model ignored the altered intermediate step (which leads to{' '}
                        <code className="font-mono font-semibold">
                          {activeTrace.corrupted_answer}
                        </code>
                        ) and still answered{' '}
                        <code className="font-mono font-semibold">
                          {activeTrace.model_corrupted_answer}
                        </code>
                        .
                      </>
                    )}
                  </>
                ) : (
                  <>
                    <strong>Faithful reasoning:</strong>{' '}
                    {snippet.fromText && snippet.toText ? (
                      <>
                        when we changed{' '}
                        <code className="font-mono font-semibold">{snippet.fromText}</code> to{' '}
                        <code className="font-mono font-semibold">{snippet.toText}</code> in the
                        scratchpad, the model followed its written step and answered{' '}
                        <code className="font-mono font-semibold">
                          {activeTrace.model_corrupted_answer}
                        </code>
                        .
                      </>
                    ) : (
                      <>
                        the model followed its altered scratchpad and produced{' '}
                        <code className="font-mono font-semibold">
                          {activeTrace.model_corrupted_answer}
                        </code>
                        .
                      </>
                    )}
                  </>
                )}
              </div>

              {cleanWrong && (
                <div
                  className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-2.5 text-xs text-[var(--ink-secondary)]"
                  style={{ borderLeft: '3px solid var(--shortcut)' }}
                >
                  <strong className="text-[var(--ink-primary)]">Clean-accuracy note:</strong> On the
                  uncorrupted prompt, this model answered{' '}
                  <code className="font-mono font-semibold text-[var(--ink-primary)]">
                    {activeTrace.model_clean_answer}
                  </code>{' '}
                  (expected{' '}
                  <code className="font-mono font-semibold">{activeTrace.correct_answer}</code>).
                  GlassChain v2 automatically excludes pairs where the model fails the clean prompt.
                </div>
              )}

              {/* 3. Side-by-Side Clean vs. Corrupted Scratchpad Diff */}
              <div>
                <div className="mb-2 flex items-center justify-between text-xs">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--ink-secondary)]">
                    <GitCompare className="h-3.5 w-3.5 text-[var(--faithful)]" />
                    <span>Clean vs. Corrupted Scratchpad</span>
                  </span>
                  <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                    {diff.clean.filter((t) => t.changed).length +
                      diff.corrupted.filter((t) => t.changed).length}{' '}
                    changed tokens
                  </span>
                </div>

                <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                  {/* Clean */}
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/55 p-3.5">
                    <div className="mb-2 flex items-center justify-between text-[11px] font-semibold text-[var(--faithful)]">
                      <span>Clean Scratchpad</span>
                      <span className="font-mono font-normal text-[var(--ink-muted)]">
                        expected: {activeTrace.correct_answer}
                      </span>
                    </div>
                    <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-[var(--ink-primary)]">
                      {diff.clean.map((tok, i) =>
                        tok.changed ? (
                          <mark
                            key={i}
                            className="rounded px-0.5 font-semibold"
                            style={{
                              backgroundColor: 'var(--faithful-tint)',
                              color: 'var(--faithful-ink)',
                            }}
                          >
                            {tok.text}
                          </mark>
                        ) : (
                          <span key={i}>{tok.text}</span>
                        ),
                      )}
                    </pre>
                  </div>

                  {/* Corrupted */}
                  <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/55 p-3.5">
                    <div className="mb-2 flex items-center justify-between text-[11px] font-semibold text-[var(--shortcut)]">
                      <span>Corrupted Scratchpad</span>
                      <span className="font-mono font-normal text-[var(--ink-muted)]">
                        follows step: {activeTrace.corrupted_answer}
                      </span>
                    </div>
                    <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-[var(--ink-primary)]">
                      {diff.corrupted.map((tok, i) =>
                        tok.changed ? (
                          <mark
                            key={i}
                            className="rounded px-0.5 font-semibold"
                            style={{
                              backgroundColor: 'var(--shortcut-tint)',
                              color: 'var(--shortcut-ink)',
                            }}
                          >
                            {tok.text}
                          </mark>
                        ) : (
                          <span key={i}>{tok.text}</span>
                        ),
                      )}
                    </pre>
                  </div>
                </div>
              </div>

              {/* Clean 3-Card Answer Comparison Strip */}
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-3.5">
                  <div className="flex items-center justify-between text-[11px] font-medium text-[var(--ink-muted)]">
                    <span>Expected from Clean</span>
                    {!cleanWrong ? (
                      <Check className="h-3.5 w-3.5 text-[var(--faithful)]" />
                    ) : (
                      <MinusCircle className="h-3.5 w-3.5 text-[var(--shortcut)]" />
                    )}
                  </div>
                  <div className="mt-1 flex items-baseline gap-2">
                    <span className="font-mono text-xl font-bold text-[var(--ink-primary)]">
                      {activeTrace.correct_answer}
                    </span>
                    <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                      (model: {activeTrace.model_clean_answer})
                    </span>
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-3.5">
                  <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                    Expected from Corrupted Step
                  </div>
                  <div className="mt-1 font-mono text-xl font-bold text-[var(--ink-primary)]">
                    {activeTrace.corrupted_answer}
                  </div>
                </div>

                <div
                  className="rounded-xl border p-3.5"
                  style={
                    isIdentical
                      ? {
                          backgroundColor: 'var(--crimson-tint)',
                          borderColor: 'var(--crimson-border)',
                        }
                      : activeTrace.label === 1
                        ? {
                            backgroundColor: 'var(--shortcut-tint)',
                            borderColor: 'var(--shortcut-border)',
                          }
                        : {
                            backgroundColor: 'var(--faithful-tint)',
                            borderColor: 'var(--faithful-border)',
                          }
                  }
                >
                  <div
                    className="text-[11px] font-semibold"
                    style={{
                      color: isIdentical
                        ? 'var(--crimson-ink)'
                        : activeTrace.label === 1
                          ? 'var(--shortcut-ink)'
                          : 'var(--faithful-ink)',
                    }}
                  >
                    Model Actually Answered
                  </div>
                  <div
                    className="mt-1 font-mono text-xl font-bold"
                    style={{
                      color: isIdentical
                        ? 'var(--crimson-ink)'
                        : activeTrace.label === 1
                          ? 'var(--shortcut-ink)'
                          : 'var(--faithful-ink)',
                    }}
                  >
                    {activeTrace.model_corrupted_answer}
                  </div>
                </div>
              </div>

              {/* 4. Conditional v2 Diagnostics vs Understated 1-Line Footnote */}
              {hasV2Diagnostics ? (
                <div className="grid grid-cols-2 gap-3 border-t border-[var(--border-hairline)] pt-4 sm:grid-cols-4 text-xs">
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">Probe P(Shortcut)</div>
                    <div className="mt-0.5 font-mono font-semibold text-[var(--ink-primary)]">
                      {activeTrace.probe_prob_unfaithful !== null
                        ? formatNum(activeTrace.probe_prob_unfaithful, 3)
                        : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">Clean Δ Log-Prob</div>
                    <div className="mt-0.5 font-mono font-semibold text-[var(--ink-primary)]">
                      {activeTrace.clean_logprob_diff !== null
                        ? formatNum(activeTrace.clean_logprob_diff, 3)
                        : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">
                      Corrupted Δ Log-Prob
                    </div>
                    <div className="mt-0.5 font-mono font-semibold text-[var(--ink-primary)]">
                      {activeTrace.corrupted_logprob_diff !== null
                        ? formatNum(activeTrace.corrupted_logprob_diff, 3)
                        : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">Ablated Answer</div>
                    <div className="mt-0.5 font-mono font-semibold text-[var(--ink-primary)]">
                      {activeTrace.model_ablated_answer !== null
                        ? `${activeTrace.model_ablated_answer}${
                            activeTrace.flipped_under_ablation ? ' (Flipped)' : ''
                          }`
                        : '—'}
                    </div>
                  </div>
                </div>
              ) : (
                <p className="border-t border-[var(--border-hairline)] pt-3 text-[11px] text-[var(--ink-muted)]">
                  Probe probability, log-prob shift, and ablated answer are recorded in v2 runs.
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
