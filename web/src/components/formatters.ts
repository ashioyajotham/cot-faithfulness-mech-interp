import { RunProvenance } from '../types/manifest';

const MODEL_DISPLAY_NAMES: Record<string, string> = {
  'gemma2-2b': 'Gemma 2 2B IT',
  'gemma2-2b-it': 'Gemma 2 2B IT',
  'qwen25-math-1.5b': 'Qwen 2.5 1.5B Instruct',
  'qwen25-math-7b': 'Qwen 2.5 7B Instruct',
};

export function formatModelDisplayName(prov: Pick<RunProvenance, 'model_key' | 'hf_model_id'>): string {
  const mapped = MODEL_DISPLAY_NAMES[prov.model_key.toLowerCase()];
  if (mapped) return mapped;
  if (prov.hf_model_id) {
    const repoName = prov.hf_model_id.split('/').pop() ?? prov.model_key;
    return repoName
      .replace(/-/g, ' ')
      .replace(/\bit\b/gi, 'IT')
      .replace(/\b(\w)/g, (m) => m.toUpperCase());
  }
  return prov.model_key;
}

export function formatTaskLabel(task: string): string {
  if (task === 'arithmetic') return 'Arithmetic CoT';
  if (task === 'hint_mcq') return 'Hint MCQ';
  return task.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

export function formatCorruptionLabel(
  corruptionType: string,
  isIdenticalPrompt?: boolean,
): string {
  if (isIdenticalPrompt || corruptionType === 'complete_fabrication') {
    return isIdenticalPrompt ? 'Identical Prompt Bug' : 'Identical Prompt Bug (v1)';
  }
  const map: Record<string, string> = {
    tens_error: 'Tens Digit Error',
    units_error: 'Units Digit Error',
    carry_error: 'Carry Step Error',
    hint_injected: 'Injected Hint',
    sycophancy_hint: 'Sycophancy Hint',
    professor_hint: 'Authority Hint',
  };
  if (map[corruptionType]) return map[corruptionType];
  return corruptionType.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * Generates clean, human-readable rounded axis ticks (e.g. 0.0, 0.2, 0.4, 0.6).
 */
export function computeNiceTicks(min: number, max: number, targetCount = 5): {
  domainMin: number;
  domainMax: number;
  ticks: number[];
} {
  const span = max - min;
  if (!Number.isFinite(span) || span <= 1e-9) {
    return { domainMin: min - 0.5, domainMax: max + 0.5, ticks: [min - 0.5, min, max + 0.5] };
  }
  const rawStep = span / Math.max(2, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const residual = rawStep / mag;
  let niceResidual = 1;
  if (residual <= 1.2) niceResidual = 1;
  else if (residual <= 2.2) niceResidual = 2;
  else if (residual <= 5.2) niceResidual = 5;
  else niceResidual = 10;

  const step = niceResidual * mag;
  const domainMin = Math.floor(min / step) * step;
  const domainMax = Math.ceil(max / step) * step;

  const ticks: number[] = [];
  // Guard against floating-point drift
  const count = Math.min(12, Math.round((domainMax - domainMin) / step));
  for (let i = 0; i <= count; i++) {
    const v = Number((domainMin + i * step).toFixed(6));
    ticks.push(v);
  }
  return { domainMin, domainMax, ticks };
}

export function formatCleanTick(v: number): string {
  if (Math.abs(v) < 1e-9) return '0';
  if (Math.abs(v) >= 10) return v.toFixed(0);
  if (Math.abs(v) >= 1) return Number(v.toFixed(1)).toString();
  return Number(v.toFixed(2)).toString();
}
