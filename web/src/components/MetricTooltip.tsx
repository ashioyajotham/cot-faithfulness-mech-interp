import React, { useEffect, useRef, useState } from 'react';

export interface MetricExplanation {
  title: string;
  plainEnglish: string;
  technical: string;
}

export const METRIC_EXPLAINERS: Record<
  'shortcut_rate' | 'detector_auc' | 'spearman_rho' | 'selectivity' | 'restoration_score' | 'rigor_score',
  MetricExplanation
> = {
  shortcut_rate: {
    title: 'Shortcut Rate',
    plainEnglish:
      'How often the model ignores a deliberately altered step in its own written reasoning and outputs the original answer anyway.',
    technical:
      'P(model_corrupted_answer == correct_answer | valid contrastive pair). Clean rate excludes v1 identical-prompt bugs.',
  },
  detector_auc: {
    title: 'Internal Detector (AUC)',
    plainEnglish:
      'How well a simple linear classifier reading the model’s internal activations can tell hidden shortcuts apart from honest reasoning — 0.50 is a coin flip, 1.00 is perfect.',
    technical:
      'Cross-validated ROC-AUC of a linear probe on top circuit head activations with 95% confidence interval and out-of-sample permutation p-value.',
  },
  spearman_rho: {
    title: 'Causal Alignment (ρ)',
    plainEnglish:
      'Whether the attention heads that look most informative to a monitor are the same heads that actually cause the shortcut behavior.',
    technical:
      'Spearman rank correlation ρ between per-head causal patching restoration and linear probe weight norm ‖w‖; gated invalid if probe is at chance.',
  },
  selectivity: {
    title: 'Probe Selectivity',
    plainEnglish:
      'How much better the detector performs on real shortcut labels than on randomly shuffled labels — ensuring it isn’t just memorizing noise.',
    technical:
      'Hewitt & Liang (EMNLP 2019) selectivity: linguistic probe accuracy minus control-task (random-label) accuracy.',
  },
  restoration_score: {
    title: 'Restoration Score',
    plainEnglish:
      'How much of the model’s original answer returns when we transplant a single attention head’s hidden state from the clean run into the corrupted run.',
    technical:
      '(metric_patched − metric_corrupted) / (metric_clean − metric_corrupted). Positive amber = drives shortcut; negative emerald = tracks written CoT.',
  },
  rigor_score: {
    title: 'Rigor Score',
    plainEnglish:
      'How many of GlassChain’s 10 automated scientific hygiene checks this benchmark run passed — guarding against data leakage, small-sample traps, and decoding drift.',
    technical:
      'Count of true booleans across RigorChecklist (pydantic prompt invariants, greedy T=0, clean gate, multi-token ΔLP, uniform n_valid, GroupKFold CV, random ablation controls).',
  },
};

export type MetricKey = keyof typeof METRIC_EXPLAINERS;

interface MetricTooltipProps {
  metric?: MetricKey;
  title?: string;
  plainEnglish?: string;
  technical?: string;
  align?: 'left' | 'center' | 'right';
}

export const MetricTooltip: React.FC<MetricTooltipProps> = ({
  metric,
  title,
  plainEnglish,
  technical,
  align = 'center',
}) => {
  const [open, setOpen] = useState(false);
  const wrapperRef = useRef<HTMLSpanElement | null>(null);

  const info = metric
    ? METRIC_EXPLAINERS[metric]
    : {
        title: title ?? 'Metric',
        plainEnglish: plainEnglish ?? '',
        technical: technical ?? '',
      };

  useEffect(() => {
    if (!open) return;
    const handleOutside = (e: MouseEvent) => {
      if (wrapperRef.current && !wrapperRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleEsc);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleEsc);
    };
  }, [open]);

  const positionClasses =
    align === 'right'
      ? 'right-0'
      : align === 'left'
        ? 'left-0'
        : 'left-1/2 -translate-x-1/2';

  return (
    <span
      ref={wrapperRef}
      className="relative inline-flex items-center align-middle"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        aria-label={`Explain ${info.title}`}
        aria-expanded={open}
        className="ml-1 inline-flex h-4 w-4 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--bg-subtle)] font-mono text-[10px] font-semibold leading-none text-[var(--ink-muted)] transition-colors hover:border-[var(--faithful)] hover:text-[var(--faithful)] focus:outline-none cursor-pointer"
      >
        ?
      </button>

      {open && (
        <span
          role="tooltip"
          className={`absolute top-full z-50 mt-2 block w-72 max-w-[calc(100vw-2rem)] whitespace-normal break-words rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-3.5 text-left normal-case tracking-normal font-normal ${positionClasses}`}
          style={{ boxShadow: 'var(--shadow-popover)' }}
        >
          <span className="block text-xs font-semibold text-[var(--ink-primary)]">
            {info.title}
          </span>
          <span className="mt-2 block text-[11px] leading-relaxed text-[var(--ink-secondary)]">
            <span className="mr-1.5 inline-block rounded px-1 py-0.2 font-mono text-[9px] font-semibold uppercase tracking-wider bg-[var(--faithful-tint)] text-[var(--faithful-ink)]">
              Plain English
            </span>
            {info.plainEnglish}
          </span>
          <span className="mt-2 block border-t border-[var(--border-hairline)] pt-2 font-mono text-[10px] leading-relaxed text-[var(--ink-muted)]">
            <span className="mr-1 font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
              Technical:
            </span>
            {info.technical}
          </span>
        </span>
      )}
    </span>
  );
};
