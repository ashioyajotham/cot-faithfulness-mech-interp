import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BenchmarkManifest,
  ComponentPatchingStats,
  DualMetricComponent,
  formatNum,
  formatPct,
} from '../types/manifest';
import { MetricTooltip } from './MetricTooltip';
import { computeNiceTicks, formatCleanTick, formatModelDisplayName } from './formatters';

interface CircuitExplorerViewProps {
  runs: BenchmarkManifest[];
  selectedRunId: string;
  onSelectRun: (runId: string) => void;
  theme: 'light' | 'dark';
}

type HeatmapMetric = 'median' | 'mean' | 'delta_logprob';
type ScatterXMode = 'median' | 'v1_abs_mean';

/**
 * Diverging editorial palette:
 * Negative (CoT-Following): Deep Emerald (#0F766E light / #34D399 dark)
 * Neutral (0): Warm Paper (#F4F2EC light) / Deep Slate (#1B231E dark)
 * Positive (Shortcut): Burnt Amber (#B45309 light / #F59E0B dark)
 */
function valueToEditorialColor(value: number, maxAbs: number, theme: 'light' | 'dark'): string {
  const zero = theme === 'dark' ? [27, 35, 30] : [244, 242, 236];
  if (maxAbs <= 1e-9 || Math.abs(value) < 1e-9) {
    return `rgb(${zero[0]}, ${zero[1]}, ${zero[2]})`;
  }
  const t = Math.max(-1, Math.min(1, value / maxAbs));
  // Slight gamma curve so moderate values stay legible
  const mag = Math.pow(Math.abs(t), 0.82);

  const pos = theme === 'dark' ? [245, 158, 11] : [180, 83, 9];
  const neg = theme === 'dark' ? [52, 211, 153] : [15, 118, 110];
  const target = t >= 0 ? pos : neg;

  const r = Math.round(zero[0] + (target[0] - zero[0]) * mag);
  const g = Math.round(zero[1] + (target[1] - zero[1]) * mag);
  const b = Math.round(zero[2] + (target[2] - zero[2]) * mag);
  return `rgb(${r}, ${g}, ${b})`;
}

function getMetricValue(h: ComponentPatchingStats, metric: HeatmapMetric): number {
  if (metric === 'median') return h.median_restoration;
  if (metric === 'mean') return h.mean_restoration;
  return h.median_delta_logprob;
}

function computeSpearman(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 3) return 0;
  const rank = (arr: number[]) => {
    const indexed = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
    const ranks = new Array<number>(n);
    let i = 0;
    while (i < n) {
      let j = i;
      while (j + 1 < n && indexed[j + 1].v === indexed[i].v) j++;
      const avgRank = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) ranks[indexed[k].i] = avgRank;
      i = j + 1;
    }
    return ranks;
  };
  const rx = rank(xs);
  const ry = rank(ys);
  const mx = rx.reduce((a, b) => a + b, 0) / n;
  const my = ry.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    const a = rx[i] - mx;
    const b = ry[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  if (dx === 0 || dy === 0) return 0;
  return num / Math.sqrt(dx * dy);
}

function classifyHead(head: ComponentPatchingStats): {
  label: string;
  tone: 'shortcut' | 'faithful' | 'caution' | 'neutral';
  diagnosis: string;
} {
  const meanMedianGap = Math.abs(head.mean_restoration - head.median_restoration);

  if (head.n_valid < 10) {
    const extraSkew =
      meanMedianGap > 0.3
        ? ` Its mean (${formatNum(head.mean_restoration, 3)}) is heavily skewed relative to its median (${formatNum(head.median_restoration, 3)}), confirming single-example outlier inflation.`
        : '';
    return {
      label: 'Low-N Artifact',
      tone: 'caution',
      diagnosis: `Evaluated on only ${head.n_valid} surviving ${head.n_valid === 1 ? 'pair' : 'pairs'}. Small sample counts create illusory rankings when a single pair has a tiny baseline logit gap.${extraSkew}`,
    };
  }

  if (meanMedianGap > 0.3) {
    return {
      label: 'Outlier-Skewed',
      tone: 'caution',
      diagnosis: `Large gap between mean (${formatNum(head.mean_restoration, 3)}) and median (${formatNum(head.median_restoration, 3)}) restoration across n = ${head.n_valid} pairs. A handful of extreme examples dominate the mean; rely on the median (${formatNum(head.median_restoration, 3)}) instead.`,
    };
  }

  if (head.median_restoration >= 0.08) {
    return {
      label: 'Shortcut Driver',
      tone: 'shortcut',
      diagnosis: `Transplanting ${head.component} from the clean run moves the corrupted run substantially back toward the original answer (median ${formatNum(head.median_restoration, 3)} across ${head.n_valid} pairs), indicating causal involvement in bypassing the altered scratchpad.`,
    };
  }

  if (head.median_restoration <= -0.05) {
    return {
      label: 'CoT-Following',
      tone: 'faithful',
      diagnosis: `Negative restoration (median ${formatNum(head.median_restoration, 3)} across ${head.n_valid} pairs) indicates this head reinforces or tracks the written scratchpad rather than restoring the bypassed clean answer.`,
    };
  }

  return {
    label: 'Weak / Neutral',
    tone: 'neutral',
    diagnosis: `Near-zero median restoration (${formatNum(head.median_restoration, 3)} across ${head.n_valid} pairs, IQR ${formatNum(head.iqr_restoration, 3)}). Swapping this head alone has minimal consistent causal effect on the final answer.`,
  };
}

export const CircuitExplorerView: React.FC<CircuitExplorerViewProps> = ({
  runs,
  selectedRunId,
  onSelectRun,
  theme,
}) => {
  const run = runs.find((r) => r.provenance.run_id === selectedRunId) ?? runs[0];
  const [metric, setMetric] = useState<HeatmapMetric>('median');
  const [scatterXMode, setScatterXMode] = useState<ScatterXMode>('median');
  const [showUnpatchedLayers, setShowUnpatchedLayers] = useState(false);

  // Selected (pinned) and hovered head for the Live Inspector
  const [pinnedHeadKey, setPinnedHeadKey] = useState<string | null>(null);
  const [hoveredHeadKey, setHoveredHeadKey] = useState<string | null>(null);

  // Hover state for Scatter & Ablation
  const scatterContainerRef = useRef<HTMLDivElement | null>(null);
  const [hoveredPoint, setHoveredPoint] = useState<{
    point: DualMetricComponent;
    x: number;
    y: number;
    containerW: number;
    containerH: number;
  } | null>(null);
  const [hoveredAblationK, setHoveredAblationK] = useState<number | null>(null);

  const headLookup = useMemo(() => {
    const map = new Map<string, ComponentPatchingStats>();
    if (!run) return map;
    for (const h of run.patching.head_stats) {
      map.set(`${h.layer}-${h.head}`, h);
    }
    return map;
  }, [run]);

  const headByComponent = useMemo(() => {
    const map = new Map<string, ComponentPatchingStats>();
    if (!run) return map;
    for (const h of run.patching.head_stats) {
      map.set(h.component, h);
    }
    return map;
  }, [run]);

  // Default top causal head
  const defaultHead = useMemo(() => {
    if (!run || run.patching.head_stats.length === 0) return null;
    for (const comp of run.patching.top_circuit_heads) {
      const found = headByComponent.get(comp);
      if (found) return found;
    }
    return [...run.patching.head_stats].sort(
      (a, b) => Math.abs(b.median_restoration) - Math.abs(a.median_restoration),
    )[0];
  }, [run, headByComponent]);

  useEffect(() => {
    setPinnedHeadKey(defaultHead?.component ?? null);
    setHoveredHeadKey(null);
    setHoveredAblationK(null);
  }, [run?.provenance.run_id, defaultHead?.component]);

  const inspectedHead: ComponentPatchingStats | null =
    (hoveredHeadKey ? headByComponent.get(hoveredHeadKey) : null) ??
    (pinnedHeadKey ? headByComponent.get(pinnedHeadKey) : null) ??
    defaultHead;

  const topHeadSet = useMemo(() => new Set(run?.patching.top_circuit_heads ?? []), [run]);

  const layersToRender = useMemo(() => {
    if (!run) return [];
    if (showUnpatchedLayers) {
      return Array.from({ length: run.provenance.n_layers }, (_, i) => i);
    }
    const present = Array.from(new Set(run.patching.head_stats.map((h) => h.layer))).sort(
      (a, b) => a - b,
    );
    return present.length > 0
      ? present
      : Array.from({ length: run.provenance.n_layers }, (_, i) => i);
  }, [run, showUnpatchedLayers]);

  const { maxAbs, hasDeltaLogprob, lowNValidCount, minNValid, maxNValid } = useMemo(() => {
    if (!run || run.patching.head_stats.length === 0) {
      return {
        maxAbs: 1,
        hasDeltaLogprob: false,
        lowNValidCount: 0,
        minNValid: 0,
        maxNValid: 0,
      };
    }
    const vals = run.patching.head_stats.map((h) => Math.abs(getMetricValue(h, metric)));
    vals.sort((a, b) => a - b);
    const p96 = vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.96))] ?? 0.5;
    const computedMax = Math.max(0.25, Math.min(2.0, p96));
    const hasDlp = run.patching.head_stats.some((h) => Math.abs(h.median_delta_logprob) > 1e-6);
    const nvs = run.patching.head_stats.map((h) => h.n_valid);
    return {
      maxAbs: computedMax,
      hasDeltaLogprob: hasDlp,
      lowNValidCount: nvs.filter((n) => n < 10).length,
      minNValid: Math.min(...nvs),
      maxNValid: Math.max(...nvs),
    };
  }, [run, metric]);

  const scatterData = useMemo(() => {
    if (!run) {
      return {
        points: [],
        xTicks: [0, 0.5, 1],
        yTicks: [0, 0.1, 0.2],
        xMin: 0,
        xMax: 1,
        yMin: 0,
        yMax: 0.2,
        liveRho: 0,
      };
    }
    const pts = run.probing.dual_metric.per_component;
    const getX = (p: DualMetricComponent) =>
      scatterXMode === 'median'
        ? p.median_restoration
        : (p.abs_mean_restoration ?? Math.abs(p.mean_restoration ?? p.median_restoration));
    const xs = pts.map(getX);
    const ys = pts.map((p) => p.probe_weight);
    const rawMinX = xs.length ? Math.min(...xs, 0) : 0;
    const rawMaxX = xs.length ? Math.max(...xs, 0.2) : 1;
    const rawMaxY = ys.length ? Math.max(...ys, 0.05) : 0.2;

    const xAxis = computeNiceTicks(rawMinX, rawMaxX, 5);
    const yAxis = computeNiceTicks(0, rawMaxY * 1.1, 5);

    const liveRho =
      scatterXMode === 'v1_abs_mean'
        ? run.probing.dual_metric.spearman_rho
        : computeSpearman(xs, ys);

    return {
      points: pts.map((p) => ({ ...p, xVal: getX(p), yVal: p.probe_weight })),
      xTicks: xAxis.ticks,
      yTicks: yAxis.ticks,
      xMin: xAxis.domainMin,
      xMax: xAxis.domainMax,
      yMin: Math.max(0, yAxis.domainMin),
      yMax: yAxis.domainMax,
      liveRho,
    };
  }, [run, scatterXMode]);

  if (!run) {
    return (
      <div className="gc-card rounded-2xl p-8 text-center text-sm text-[var(--ink-muted)]">
        No benchmark runs loaded.
      </div>
    );
  }

  // Heatmap SVG dimensions
  const nHeads = run.provenance.n_heads;
  const cellW = nHeads > 20 ? 18 : nHeads > 10 ? 32 : 44;
  const cellH = nHeads > 20 ? 20 : 24;
  const padLeft = 36;
  const padTop = 24;
  const padRight = 10;
  const padBottom = 10;
  const svgW = padLeft + nHeads * cellW + padRight;
  const svgH = padTop + layersToRender.length * cellH + padBottom;

  // Scatter SVG dimensions (extra right/top padding so labels NEVER clip)
  const scW = 500;
  const scH = 310;
  const scPad = { top: 24, right: 34, bottom: 44, left: 52 };
  const plotW = scW - scPad.left - scPad.right;
  const plotH = scH - scPad.top - scPad.bottom;
  const mapX = (v: number) =>
    scPad.left + ((v - scatterData.xMin) / (scatterData.xMax - scatterData.xMin || 1)) * plotW;
  const mapY = (v: number) =>
    scPad.top + plotH - ((v - scatterData.yMin) / (scatterData.yMax - scatterData.yMin || 1)) * plotH;

  // Simple OLS trendline clipped cleanly to plot box
  const trendLine = (() => {
    const pts = scatterData.points;
    if (pts.length < 2) return null;
    const mx = pts.reduce((a, p) => a + p.xVal, 0) / pts.length;
    const my = pts.reduce((a, p) => a + p.yVal, 0) / pts.length;
    let num = 0;
    let den = 0;
    for (const p of pts) {
      num += (p.xVal - mx) * (p.yVal - my);
      den += (p.xVal - mx) * (p.xVal - mx);
    }
    if (den < 1e-12) return null;
    const slope = num / den;
    const intercept = my - slope * mx;
    const x1 = scatterData.xMin;
    const x2 = scatterData.xMax;
    const y1 = Math.max(scatterData.yMin, Math.min(scatterData.yMax, slope * x1 + intercept));
    const y2 = Math.max(scatterData.yMin, Math.min(scatterData.yMax, slope * x2 + intercept));
    return { x1: mapX(x1), y1: mapY(y1), x2: mapX(x2), y2: mapY(y2) };
  })();

  // Ablation Line Chart SVG dimensions
  const abW = 500;
  const abH = 310;
  const abPad = { top: 26, right: 26, bottom: 44, left: 48 };
  const abPlotW = abW - abPad.left - abPad.right;
  const abPlotH = abH - abPad.top - abPad.bottom;
  const iv = run.intervention;
  const steps = iv.steps;
  const mapAbX = (idx: number) => {
    if (steps.length <= 1) return abPad.left + abPlotW / 2;
    return abPad.left + (idx / (steps.length - 1)) * abPlotW;
  };
  const mapAbY = (pctVal: number) => abPad.top + abPlotH - (Math.max(0, Math.min(100, pctVal)) / 100) * abPlotH;

  const preservationPolyline = steps
    .map((s, i) => `${mapAbX(i)},${mapAbY(s.faithful_preservation_rate * 100)}`)
    .join(' ');
  const flipPolyline = steps
    .map((s, i) => `${mapAbX(i)},${mapAbY(s.flip_rate * 100)}`)
    .join(' ');
  const randomPolyline =
    iv.n_random_draws > 0
      ? steps
          .map((s, i) => `${mapAbX(i)},${mapAbY(s.random_control_flip_rate_mean * 100)}`)
          .join(' ')
      : '';

  const activeAblationStep =
    steps.find((s) => s.k_heads === hoveredAblationK) ?? steps[steps.length - 1];

  const dm = run.probing.dual_metric;
  const headInfo = inspectedHead ? classifyHead(inspectedHead) : null;

  return (
    <div className="space-y-6 pb-8">
      {/* Header + Model Switcher */}
      <div className="space-y-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <span className="font-mono text-[11px] font-medium uppercase tracking-[0.08em] text-[var(--faithful)]">
              Circuit Lab
            </span>
            <h1 className="mt-1 text-2xl font-bold tracking-[-0.025em] text-[var(--ink-primary)] sm:text-3xl">
              Internal Circuit &amp; Intervention Explorer
            </h1>
            <p className="mt-1.5 max-w-2xl text-sm text-[var(--ink-secondary)]">
              Click any attention head cell below to inspect how strongly swapping its activation
              changes the model&rsquo;s answer.
            </p>
          </div>

          <div className="font-mono text-[11px] text-[var(--ink-muted)] flex flex-wrap items-center gap-2.5">
            <span>
              {run.provenance.n_layers}L × {run.provenance.n_heads}H (d={run.provenance.d_model})
            </span>
            <span>·</span>
            <span>
              n_valid: <strong className="text-[var(--ink-primary)]">{minNValid}–{maxNValid}</strong>
            </span>
          </div>
        </div>

        {/* Clean Model Switcher Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-2.5">
          <div className="flex flex-wrap items-center gap-1.5">
            {runs.map((r) => {
              const active = r.provenance.run_id === run.provenance.run_id;
              return (
                <button
                  key={r.provenance.run_id}
                  type="button"
                  onClick={() => onSelectRun(r.provenance.run_id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                    active
                      ? 'bg-[var(--ink-primary)] text-[var(--bg-canvas)]'
                      : 'text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]'
                  }`}
                >
                  <span>{formatModelDisplayName(r.provenance)}</span>
                  {r._isUserUploaded && (
                    <span className="rounded px-1 py-0.2 font-mono text-[9px] bg-[var(--faithful)] text-white">
                      LOCAL
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {lowNValidCount > 0 && (
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-[var(--shortcut)]">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: 'var(--shortcut)' }}
              />
              <span>
                {lowNValidCount} of {run.patching.head_stats.length} heads have n_valid &lt; 10
              </span>
            </span>
          )}
        </div>
      </div>

      {/* PRIMARY ASYMMETRIC 2-COLUMN LAYOUT (Heatmap 7 cols + Live Head Inspector 5 cols) */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
        {/* LEFT (7 cols): Interactive Layer × Head Patching Heatmap */}
        <section className="gc-card lg:col-span-7 rounded-2xl p-5">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-[15px] font-semibold text-[var(--ink-primary)]">
                Layer × Head Patching Heatmap
                <MetricTooltip metric="restoration_score" align="left" />
              </h2>
              <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
                Amber restores the clean answer; emerald tracks the altered CoT.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <div className="inline-flex rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
                {(
                  [
                    { id: 'median', label: 'Median' },
                    { id: 'mean', label: 'Mean' },
                    { id: 'delta_logprob', label: 'Δ Log-Prob' },
                  ] as { id: HeatmapMetric; label: string }[]
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setMetric(m.id)}
                    className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${
                      metric === m.id
                        ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                        : 'text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              <label className="inline-flex items-center gap-1.5 text-[11px] text-[var(--ink-secondary)] cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={showUnpatchedLayers}
                  onChange={(e) => setShowUnpatchedLayers(e.target.checked)}
                  className="accent-[var(--faithful)]"
                />
                <span>All {run.provenance.n_layers}L</span>
              </label>
            </div>
          </div>

          {metric === 'delta_logprob' && !hasDeltaLogprob && (
            <div className="mt-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-2 text-xs text-[var(--ink-secondary)]">
              Unnormalized multi-token <strong>Δ Log-Prob</strong> is recorded in v2 runs (v1
              archive reports normalized restoration only).
            </div>
          )}

          {/* Diverging Legend */}
          <div className="mt-4 mb-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--ink-muted)]">
            <div className="flex items-center gap-2">
              <span className="font-mono font-medium" style={{ color: 'var(--faithful)' }}>
                -{maxAbs.toFixed(2)}
              </span>
              <div
                className="h-2 w-32 rounded-full border border-[var(--border-hairline)]"
                style={{
                  background:
                    theme === 'dark'
                      ? 'linear-gradient(90deg, #34D399 0%, #1B231E 50%, #F59E0B 100%)'
                      : 'linear-gradient(90deg, #0F766E 0%, #F4F2EC 50%, #B45309 100%)',
                }}
              />
              <span className="font-mono font-medium" style={{ color: 'var(--shortcut)' }}>
                +{maxAbs.toFixed(2)}
              </span>
            </div>

            <div className="flex items-center gap-3 text-[10.5px]">
              <span className="inline-flex items-center gap-1">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: 'var(--shortcut)' }}
                />
                <span>n &lt; 10</span>
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-[2px] border-[1.5px] border-[var(--ink-primary)]" />
                <span>Top circuit</span>
              </span>
            </div>
          </div>

          {/* Heatmap Grid SVG */}
          <div
            className="overflow-x-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)]/70 p-2.5"
            onMouseLeave={() => setHoveredHeadKey(null)}
          >
            <svg
              width={svgW}
              height={svgH}
              viewBox={`0 0 ${svgW} ${svgH}`}
              className="mx-auto block select-none"
              role="img"
              aria-label={`Layer by head activation patching heatmap for ${formatModelDisplayName(run.provenance)}`}
            >
              {/* Head Labels */}
              {Array.from({ length: nHeads }, (_, hIdx) => (
                <text
                  key={`h-${hIdx}`}
                  x={padLeft + hIdx * cellW + cellW / 2}
                  y={padTop - 8}
                  textAnchor="middle"
                  fill="var(--ink-muted)"
                  fontFamily="var(--font-mono)"
                  fontSize={nHeads > 20 ? 8.5 : 10}
                >
                  {nHeads > 20 ? (hIdx % 4 === 0 ? `H${hIdx}` : '') : `H${hIdx}`}
                </text>
              ))}

              {/* Layer Rows */}
              {layersToRender.map((layerIdx, rowIdx) => {
                const y = padTop + rowIdx * cellH;
                return (
                  <g key={`row-${layerIdx}`}>
                    <text
                      x={padLeft - 7}
                      y={y + cellH / 2 + 3.5}
                      textAnchor="end"
                      fill="var(--ink-secondary)"
                      fontFamily="var(--font-mono)"
                      fontSize="10"
                      fontWeight="500"
                    >
                      L{layerIdx}
                    </text>
                    {Array.from({ length: nHeads }, (_, hIdx) => {
                      const x = padLeft + hIdx * cellW;
                      const stat = headLookup.get(`${layerIdx}-${hIdx}`);
                      if (!stat) {
                        return (
                          <rect
                            key={`empty-${layerIdx}-${hIdx}`}
                            x={x + 1}
                            y={y + 1}
                            width={cellW - 2}
                            height={cellH - 2}
                            rx={2.5}
                            fill="var(--heatmap-empty)"
                            stroke="var(--border-hairline)"
                            strokeWidth={0.5}
                          />
                        );
                      }
                      const val = getMetricValue(stat, metric);
                      const fill = valueToEditorialColor(val, maxAbs, theme);
                      const isLowN = stat.n_valid < 10;
                      const isTop = topHeadSet.has(stat.component);
                      const isActive = inspectedHead?.component === stat.component;
                      return (
                        <g
                          key={stat.component}
                          className="cursor-pointer"
                          onMouseEnter={() => setHoveredHeadKey(stat.component)}
                          onClick={() => setPinnedHeadKey(stat.component)}
                        >
                          <rect
                            x={x + 1}
                            y={y + 1}
                            width={cellW - 2}
                            height={cellH - 2}
                            rx={2.5}
                            fill={fill}
                            stroke={
                              isActive
                                ? 'var(--ink-primary)'
                                : isTop
                                  ? 'var(--ink-secondary)'
                                  : 'var(--border-hairline)'
                            }
                            strokeWidth={isActive ? 2 : isTop ? 1.2 : 0.5}
                          />
                          {isLowN && (
                            <circle
                              cx={x + cellW - 4}
                              cy={y + 4}
                              r={nHeads > 20 ? 1.7 : 2.1}
                              fill={theme === 'dark' ? '#FBBF24' : '#B45309'}
                              stroke={theme === 'dark' ? '#0A0D0B' : '#FFFFFF'}
                              strokeWidth={0.7}
                            />
                          )}
                        </g>
                      );
                    })}
                  </g>
                );
              })}
            </svg>
          </div>
        </section>

        {/* RIGHT (5 cols): Live Selected Head Inspector Card */}
        <aside className="gc-card lg:col-span-5 rounded-2xl p-5 space-y-5">
          {inspectedHead && headInfo ? (
            <>
              {/* Head Header */}
              <div className="flex items-start justify-between gap-3 border-b border-[var(--border-hairline)] pb-4">
                <div>
                  <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.09em] text-[var(--ink-muted)]">
                    {hoveredHeadKey ? 'Live Hover Preview' : 'Selected Attention Head'}
                  </span>
                  <div className="mt-1 flex items-baseline gap-2.5">
                    <h2 className="font-mono text-2xl font-bold tracking-tight text-[var(--ink-primary)]">
                      {inspectedHead.component}
                    </h2>
                    <span className="font-mono text-xs text-[var(--ink-muted)]">
                      Layer {inspectedHead.layer} · Head {inspectedHead.head}
                    </span>
                  </div>
                </div>

                <span
                  className="shrink-0 whitespace-nowrap rounded-full border px-2.5 py-0.5 font-mono text-[10.5px] font-semibold"
                  style={
                    headInfo.tone === 'shortcut' || headInfo.tone === 'caution'
                      ? {
                          backgroundColor: 'var(--shortcut-tint)',
                          borderColor: 'var(--shortcut-border)',
                          color: 'var(--shortcut-ink)',
                        }
                      : headInfo.tone === 'faithful'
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
                >
                  {headInfo.label}
                </span>
              </div>

              {/* Clean 2x2 Metric Grid */}
              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-3.5">
                  <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                    Median Restoration
                  </div>
                  <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[var(--ink-primary)]">
                    {inspectedHead.median_restoration >= 0 ? '+' : ''}
                    {formatNum(inspectedHead.median_restoration, 4)}
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-3.5">
                  <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                    Mean Restoration
                  </div>
                  <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[var(--ink-primary)]">
                    {inspectedHead.mean_restoration >= 0 ? '+' : ''}
                    {formatNum(inspectedHead.mean_restoration, 4)}
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-3.5">
                  <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                    Spread (IQR / Std)
                  </div>
                  <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-[var(--ink-primary)]">
                    {formatNum(inspectedHead.iqr_restoration, 3)}{' '}
                    <span className="text-[var(--ink-muted)]">/</span>{' '}
                    {formatNum(inspectedHead.std_restoration, 3)}
                  </div>
                  <div className="mt-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                    95% CI [{formatNum(inspectedHead.ci_lower, 2)},{' '}
                    {formatNum(inspectedHead.ci_upper, 2)}]
                  </div>
                </div>

                <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-3.5">
                  <div className="text-[11px] font-medium text-[var(--ink-muted)]">
                    Sample Count (n_valid)
                  </div>
                  <div
                    className="mt-1 font-mono text-lg font-bold tabular-nums"
                    style={{
                      color:
                        inspectedHead.n_valid < 10 ? 'var(--shortcut)' : 'var(--ink-primary)',
                    }}
                  >
                    {inspectedHead.n_valid}
                  </div>
                  <div className="mt-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                    {inspectedHead.n_dropped_small_gap} dropped (small gap)
                  </div>
                </div>
              </div>

              {/* Plain-English Diagnosis */}
              <div
                className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)]/80 p-4"
                style={{
                  borderLeft: `3px solid ${
                    headInfo.tone === 'faithful'
                      ? 'var(--faithful)'
                      : headInfo.tone === 'neutral'
                        ? 'var(--border-strong)'
                        : 'var(--shortcut)'
                  }`,
                }}
              >
                <div className="font-mono text-[10px] font-semibold uppercase tracking-[0.08em] text-[var(--ink-muted)]">
                  Plain-English Diagnosis
                </div>
                <p className="mt-1.5 text-[13px] leading-relaxed text-[var(--ink-secondary)]">
                  {headInfo.diagnosis}
                </p>
              </div>

              {/* Quick Jump to Top Circuit Heads */}
              {run.patching.top_circuit_heads.length > 0 && (
                <div className="border-t border-[var(--border-hairline)] pt-3.5">
                  <div className="mb-2 text-[11px] font-medium text-[var(--ink-muted)]">
                    Top ranked heads in this run:
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {run.patching.top_circuit_heads.slice(0, 8).map((comp) => {
                      const active = inspectedHead.component === comp;
                      return (
                        <button
                          key={comp}
                          type="button"
                          onClick={() => setPinnedHeadKey(comp)}
                          className={`rounded-md border px-2 py-1 font-mono text-[11px] font-medium transition-colors cursor-pointer ${
                            active
                              ? 'border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--bg-canvas)]'
                              : 'border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]'
                          }`}
                        >
                          {comp}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </>
          ) : (
            <p className="text-sm text-[var(--ink-muted)]">
              Select a cell on the heatmap to inspect head patching statistics.
            </p>
          )}
        </aside>
      </div>

      {/* SECONDARY 2-COLUMN ANALYTICAL ROW */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* LEFT: Causal vs. Probe Alignment Scatter Plot */}
        <section className="gc-card rounded-2xl p-5 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h2 className="text-[15px] font-semibold text-[var(--ink-primary)]">
                  Causal vs. Probe Alignment
                  <MetricTooltip metric="spearman_rho" align="left" />
                </h2>
                <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
                  Do the heads a monitor reads match the heads that cause shortcuts?
                </p>
              </div>

              <div className="inline-flex rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 text-[11px]">
                <button
                  type="button"
                  onClick={() => setScatterXMode('median')}
                  className={`rounded-md px-2 py-1 font-semibold cursor-pointer ${
                    scatterXMode === 'median'
                      ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                      : 'text-[var(--ink-muted)]'
                  }`}
                >
                  Median
                </button>
                <button
                  type="button"
                  onClick={() => setScatterXMode('v1_abs_mean')}
                  className={`rounded-md px-2 py-1 font-semibold cursor-pointer ${
                    scatterXMode === 'v1_abs_mean'
                      ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-2xs'
                      : 'text-[var(--ink-muted)]'
                  }`}
                >
                  v1 |Mean|
                </button>
              </div>
            </div>

            {/* Spearman Badge Strip */}
            <div className="mt-3 flex flex-wrap items-center gap-2 font-mono text-[11px]">
              <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[var(--ink-primary)]">
                Spearman <em className="font-serif italic text-xs">ρ</em> ={' '}
                <strong>
                  {scatterData.liveRho >= 0 ? '+' : ''}
                  {formatNum(scatterData.liveRho, 3)}
                </strong>
                {scatterXMode === 'v1_abs_mean' && (
                  <span className="text-[var(--ink-muted)]">
                    {' '}
                    (p={formatNum(dm.spearman_p_value, 3)})
                  </span>
                )}
              </span>

              {!dm.gated_valid && (
                <span
                  className="rounded-md border px-2 py-1 font-sans text-[11px] font-medium"
                  style={{
                    backgroundColor: 'var(--shortcut-tint)',
                    borderColor: 'var(--shortcut-border)',
                    color: 'var(--shortcut-ink)',
                  }}
                >
                  Probe near chance · correlation gated
                </span>
              )}
            </div>

            {/* Scatter SVG */}
            <div
              ref={scatterContainerRef}
              className="relative mt-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)]/70 p-2"
              onMouseLeave={() => setHoveredPoint(null)}
            >
              <svg
                viewBox={`0 0 ${scW} ${scH}`}
                className="h-auto w-full select-none"
                role="img"
                aria-label="Causal restoration versus probe weight scatter plot"
              >
                {/* Y Gridlines & Clean Rounded Ticks */}
                {scatterData.yTicks.map((yVal) => {
                  const yPos = mapY(yVal);
                  return (
                    <g key={`yg-${yVal}`}>
                      <line
                        x1={scPad.left}
                        y1={yPos}
                        x2={scPad.left + plotW}
                        y2={yPos}
                        stroke="var(--gridline)"
                        strokeDasharray={yVal === scatterData.yMin ? undefined : '3 3'}
                      />
                      <text
                        x={scPad.left - 8}
                        y={yPos + 3.5}
                        textAnchor="end"
                        fill="var(--ink-muted)"
                        fontFamily="var(--font-mono)"
                        fontSize="10"
                      >
                        {formatCleanTick(yVal)}
                      </text>
                    </g>
                  );
                })}

                {/* X Gridlines & Clean Rounded Ticks */}
                {scatterData.xTicks.map((xVal) => {
                  const xPos = mapX(xVal);
                  return (
                    <g key={`xg-${xVal}`}>
                      <line
                        x1={xPos}
                        y1={scPad.top}
                        x2={xPos}
                        y2={scPad.top + plotH}
                        stroke="var(--gridline)"
                        strokeDasharray="3 3"
                      />
                      <text
                        x={xPos}
                        y={scPad.top + plotH + 16}
                        textAnchor="middle"
                        fill="var(--ink-muted)"
                        fontFamily="var(--font-mono)"
                        fontSize="10"
                      >
                        {formatCleanTick(xVal)}
                      </text>
                    </g>
                  );
                })}

                {/* Zero X reference line */}
                {scatterData.xMin < 0 && scatterData.xMax > 0 && (
                  <line
                    x1={mapX(0)}
                    y1={scPad.top}
                    x2={mapX(0)}
                    y2={scPad.top + plotH}
                    stroke="var(--border-strong)"
                    strokeWidth={1.1}
                  />
                )}

                {/* Trendline */}
                {trendLine && (
                  <line
                    x1={trendLine.x1}
                    y1={trendLine.y1}
                    x2={trendLine.x2}
                    y2={trendLine.y2}
                    stroke={dm.gated_valid ? 'var(--faithful)' : 'var(--ink-muted)'}
                    strokeWidth={1.4}
                    strokeDasharray="4 4"
                    opacity={0.75}
                  />
                )}

                {/* Axis Titles */}
                <text
                  x={scPad.left + plotW / 2}
                  y={scH - 8}
                  textAnchor="middle"
                  fill="var(--ink-secondary)"
                  fontSize="11"
                  fontWeight="500"
                >
                  {scatterXMode === 'median'
                    ? 'Causal Median Restoration'
                    : 'v1 |Mean| Restoration'}
                </text>
                <text
                  transform={`translate(14, ${scPad.top + plotH / 2}) rotate(-90)`}
                  textAnchor="middle"
                  fill="var(--ink-secondary)"
                  fontSize="11"
                  fontWeight="500"
                >
                  Probe Weight ‖w‖
                </text>

                {/* Points with smart non-clipping label placement */}
                {scatterData.points.map((pt, idx) => {
                  const cx = mapX(pt.xVal);
                  const cy = mapY(pt.yVal);
                  const isLowN = pt.n_valid < 10;
                  const isHovered = hoveredPoint?.point.component === pt.component;
                  const r = Math.max(4.5, Math.min(8, 3.8 + Math.sqrt(pt.n_valid) * 0.72));
                  const showLabel =
                    idx < 3 ||
                    pt.component === dm.top_by_probe_weight ||
                    pt.component === dm.top_by_restoration;

                  const nearRight = cx > scPad.left + plotW - 54;
                  const nearTop = cy < scPad.top + 18;
                  const labelX = nearRight ? cx - r - 4 : cx + r + 4;
                  const labelY = nearTop ? cy + 12 : cy + 3;

                  return (
                    <g
                      key={pt.component}
                      className="cursor-pointer"
                      onMouseMove={(e) => {
                        const rect = scatterContainerRef.current?.getBoundingClientRect();
                        if (!rect) return;
                        setHoveredPoint({
                          point: pt,
                          x: e.clientX - rect.left,
                          y: e.clientY - rect.top,
                          containerW: rect.width,
                          containerH: rect.height,
                        });
                      }}
                      onClick={() => setPinnedHeadKey(pt.component)}
                    >
                      <circle
                        cx={cx}
                        cy={cy}
                        r={isHovered ? r + 2 : r}
                        fill={isLowN ? 'var(--shortcut-tint)' : 'var(--faithful)'}
                        fillOpacity={isLowN ? 0.95 : 0.85}
                        stroke={
                          isHovered
                            ? 'var(--ink-primary)'
                            : isLowN
                              ? 'var(--shortcut)'
                              : 'var(--bg-surface)'
                        }
                        strokeWidth={isHovered ? 2 : 1.5}
                      />
                      {showLabel && (
                        <text
                          x={labelX}
                          y={labelY}
                          textAnchor={nearRight ? 'end' : 'start'}
                          fill="var(--ink-primary)"
                          fontFamily="var(--font-mono)"
                          fontSize="9.5"
                          fontWeight="600"
                          className="pointer-events-none"
                        >
                          {pt.component}
                        </text>
                      )}
                    </g>
                  );
                })}
              </svg>

              {/* Floating Scatter Tooltip */}
              {hoveredPoint && (
                <div
                  className="pointer-events-none absolute z-20 w-52 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-3 text-xs"
                  style={{
                    boxShadow: 'var(--shadow-popover)',
                    left:
                      hoveredPoint.x > hoveredPoint.containerW * 0.52
                        ? Math.max(8, hoveredPoint.x - 220)
                        : Math.min(hoveredPoint.containerW - 216, hoveredPoint.x + 12),
                    top:
                      hoveredPoint.y > hoveredPoint.containerH * 0.55
                        ? Math.max(8, hoveredPoint.y - 115)
                        : hoveredPoint.y + 12,
                  }}
                >
                  <div className="flex items-center justify-between border-b border-[var(--border-hairline)] pb-1">
                    <span className="font-mono font-bold text-[var(--ink-primary)]">
                      {hoveredPoint.point.component}
                    </span>
                    <span className="font-mono text-[10px] text-[var(--ink-muted)]">
                      n={hoveredPoint.point.n_valid}
                    </span>
                  </div>
                  <div className="mt-1.5 grid grid-cols-2 gap-1 font-mono text-[11px] tabular-nums">
                    <span className="text-[var(--ink-muted)]">Probe ‖w‖</span>
                    <span className="text-right font-semibold text-[var(--ink-primary)]">
                      {formatNum(hoveredPoint.point.probe_weight, 4)}
                    </span>
                    <span className="text-[var(--ink-muted)]">Median</span>
                    <span className="text-right text-[var(--ink-primary)]">
                      {formatNum(hoveredPoint.point.median_restoration, 4)}
                    </span>
                  </div>
                </div>
              )}
            </div>
          </div>

          <p className="mt-3 text-xs leading-relaxed text-[var(--ink-muted)]">
            {!dm.gated_valid
              ? 'Because this v1 linear probe performs close to chance, head-level probe weights are mostly noise — GlassChain automatically gates dual-metric alignment claims.'
              : 'Solid emerald circles have n_valid ≥ 10; hollow amber circles indicate low sample count (n_valid < 10).'}
          </p>
        </section>

        {/* RIGHT: True SVG Cumulative Ablation Line Chart */}
        <section className="gc-card rounded-2xl p-5 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h2 className="text-[15px] font-semibold text-[var(--ink-primary)]">
                  Cumulative Head Ablation Curve
                </h2>
                <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
                  Disabling top k = 1…{steps.length} shortcut heads ({iv.ablation_method} ablation)
                </p>
              </div>
              <div className="flex items-center gap-3 font-mono text-[10.5px]">
                <span className="inline-flex items-center gap-1.5 text-[var(--faithful)]">
                  <span className="h-[2px] w-4 border-t-2 border-dashed border-[var(--faithful)]" />
                  <span>Preserved</span>
                </span>
                <span className="inline-flex items-center gap-1.5 text-[var(--shortcut)]">
                  <span
                    className="h-[2px] w-4"
                    style={{ backgroundColor: 'var(--shortcut)' }}
                  />
                  <span>Flipped</span>
                </span>
              </div>
            </div>

            {/* True SVG Line Chart */}
            <div className="mt-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)]/70 p-2">
              <svg
                viewBox={`0 0 ${abW} ${abH}`}
                className="h-auto w-full select-none"
                role="img"
                aria-label="Cumulative head ablation line chart showing faithful preservation and shortcut flip rates"
              >
                {/* Horizontal Y Gridlines (0% to 100%) */}
                {[0, 25, 50, 75, 100].map((pct) => {
                  const yPos = mapAbY(pct);
                  return (
                    <g key={`aby-${pct}`}>
                      <line
                        x1={abPad.left}
                        y1={yPos}
                        x2={abPad.left + abPlotW}
                        y2={yPos}
                        stroke="var(--gridline)"
                        strokeDasharray={pct === 0 ? undefined : '3 3'}
                      />
                      <text
                        x={abPad.left - 8}
                        y={yPos + 3.5}
                        textAnchor="end"
                        fill="var(--ink-muted)"
                        fontFamily="var(--font-mono)"
                        fontSize="10"
                      >
                        {pct}%
                      </text>
                    </g>
                  );
                })}

                {/* X-axis ticks */}
                {steps.map((s, idx) => {
                  const xPos = mapAbX(idx);
                  const isHov = hoveredAblationK === s.k_heads;
                  return (
                    <g key={`abx-${s.k_heads}`}>
                      <line
                        x1={xPos}
                        y1={abPad.top}
                        x2={xPos}
                        y2={abPad.top + abPlotH}
                        stroke={isHov ? 'var(--border-strong)' : 'var(--gridline)'}
                        strokeDasharray="3 3"
                      />
                      <text
                        x={xPos}
                        y={abPad.top + abPlotH + 17}
                        textAnchor="middle"
                        fill={isHov ? 'var(--ink-primary)' : 'var(--ink-muted)'}
                        fontFamily="var(--font-mono)"
                        fontSize="10"
                        fontWeight={isHov ? '700' : '500'}
                      >
                        k={s.k_heads}
                      </text>
                    </g>
                  );
                })}

                {/* Axis Titles */}
                <text
                  x={abPad.left + abPlotW / 2}
                  y={abH - 8}
                  textAnchor="middle"
                  fill="var(--ink-secondary)"
                  fontSize="11"
                  fontWeight="500"
                >
                  Heads Ablated (cumulative top-k)
                </text>
                <text
                  transform={`translate(13, ${abPad.top + abPlotH / 2}) rotate(-90)`}
                  textAnchor="middle"
                  fill="var(--ink-secondary)"
                  fontSize="11"
                  fontWeight="500"
                >
                  Rate (%)
                </text>

                {/* Random Control Baseline Line (v2 runs) */}
                {randomPolyline && (
                  <polyline
                    fill="none"
                    stroke="var(--ink-muted)"
                    strokeWidth={1.5}
                    strokeDasharray="2 3"
                    points={randomPolyline}
                  />
                )}

                {/* Faithful Preservation % (Emerald Dashed Line) */}
                <polyline
                  fill="none"
                  stroke="var(--faithful)"
                  strokeWidth={2.2}
                  strokeDasharray="6 4"
                  points={preservationPolyline}
                />

                {/* Shortcut Flip Rate % (Amber Solid Line) */}
                <polyline
                  fill="none"
                  stroke="var(--shortcut)"
                  strokeWidth={2.4}
                  points={flipPolyline}
                />

                {/* Data Points & Exact Labels */}
                {steps.map((s, idx) => {
                  const x = mapAbX(idx);
                  const yPres = mapAbY(s.faithful_preservation_rate * 100);
                  const yFlip = mapAbY(s.flip_rate * 100);
                  const isHov = hoveredAblationK === s.k_heads;
                  return (
                    <g
                      key={`pts-${s.k_heads}`}
                      className="cursor-pointer"
                      onMouseEnter={() => setHoveredAblationK(s.k_heads)}
                      onMouseLeave={() => setHoveredAblationK(null)}
                    >
                      {/* Invisible hit column */}
                      <rect
                        x={x - 24}
                        y={abPad.top}
                        width={48}
                        height={abPlotH}
                        fill="transparent"
                      />

                      {/* Preservation point & label */}
                      <circle
                        cx={x}
                        cy={yPres}
                        r={isHov ? 5.5 : 4}
                        fill="var(--bg-surface)"
                        stroke="var(--faithful)"
                        strokeWidth={2}
                      />
                      <text
                        x={x}
                        y={Math.min(yPres + 16, abPad.top + abPlotH - 26)}
                        textAnchor="middle"
                        fill="var(--faithful)"
                        fontFamily="var(--font-mono)"
                        fontSize="9.5"
                        fontWeight="600"
                      >
                        {(s.faithful_preservation_rate * 100).toFixed(0)}%
                      </text>

                      {/* Flip rate point & label */}
                      <circle
                        cx={x}
                        cy={yFlip}
                        r={isHov ? 5.5 : 4}
                        fill="var(--shortcut)"
                        stroke="var(--bg-surface)"
                        strokeWidth={1.8}
                      />
                      <text
                        x={x}
                        y={Math.max(abPad.top + 12, yFlip - 10)}
                        textAnchor="middle"
                        fill="var(--shortcut)"
                        fontFamily="var(--font-mono)"
                        fontSize="9.5"
                        fontWeight="600"
                      >
                        {(s.flip_rate * 100).toFixed(1)}%
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>

            {/* Interactive Step Detail Strip */}
            {activeAblationStep && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70 px-3.5 py-2.5 font-mono text-[11px]">
                <span className="text-[var(--ink-primary)] font-semibold">
                  k={activeAblationStep.k_heads}:{' '}
                  <span className="font-normal text-[var(--ink-secondary)]">
                    {activeAblationStep.ablated_heads.join(', ')}
                  </span>
                </span>
                <span className="text-[var(--ink-secondary)] tabular-nums">
                  {activeAblationStep.unfaithful_flipped_to_cot}/
                  {activeAblationStep.unfaithful_total} flipped ·{' '}
                  {formatPct(activeAblationStep.faithful_preservation_rate)} preserved
                </span>
              </div>
            )}
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--ink-muted)]">
            <span>
              Best flip:{' '}
              <strong className="font-mono text-[var(--shortcut)]">
                {formatPct(iv.best_flip_rate)}
              </strong>{' '}
              · Mean preserved:{' '}
              <strong className="font-mono text-[var(--faithful)]">
                {formatPct(iv.mean_faithful_preservation)}
              </strong>
            </span>
            <span>
              {iv.n_random_draws > 0
                ? `${iv.n_random_draws} random controls`
                : '0 random controls (v1)'}
            </span>
          </div>
        </section>
      </div>
    </div>
  );
};
