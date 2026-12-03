"""Multi-token log-probability difference metrics and robust patching statistics.

Fixes v1 bugs:
- Multi-token log-probability difference sums log P(t_i | prompt, t_<i) across ALL
  answer tokens instead of indexing only the final token `[0, -1]`.
- Denominator-explosion protection via `min_gap` threshold.
- Robust aggregation using median, IQR, 10% trimmed mean, and bootstrap 95% CI
  on the median (Zhang & Nanda, ICLR 2024).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy.stats import trim_mean

from cot_faithfulness.models import HookSpec, ModelBackend
from cot_faithfulness.schema import ComponentPatchingStats


def format_answer_continuation(prompt: str, answer: str) -> str:
    """Match natural whitespace boundary between prompt ending and candidate answer."""
    if prompt.endswith(":") and not answer.startswith(" "):
        return f" {answer}"
    return answer


def compute_multi_token_logprob_diff(
    backend: ModelBackend,
    prompt: str,
    clean_answer: str,
    corrupted_answer: str,
    fwd_hooks: Sequence[HookSpec] | None = None,
) -> float:
    """Compute `log P(clean_answer | prompt) - log P(corrupted_answer | prompt)` over ALL tokens."""
    clean_cont = format_answer_continuation(prompt, clean_answer)
    corrupt_cont = format_answer_continuation(prompt, corrupted_answer)
    pair_fn = getattr(backend, "answer_logprob_pair", None)
    if callable(pair_fn):
        lp_clean, lp_corrupt = pair_fn(prompt, clean_cont, corrupt_cont, fwd_hooks=fwd_hooks)
        return float(lp_clean - lp_corrupt)
    lp_clean = backend.answer_logprob(prompt, clean_cont, fwd_hooks=fwd_hooks)
    lp_corrupt = backend.answer_logprob(prompt, corrupt_cont, fwd_hooks=fwd_hooks)
    return float(lp_clean - lp_corrupt)


def compute_restoration(
    clean_metric: float,
    corrupted_metric: float,
    patched_metric: float,
    min_gap: float = 0.5,
) -> tuple[float | None, float]:
    """Compute normalized restoration score and raw delta logprob diff.

    Returns `(restoration, delta_logprob)` where `restoration` is `None` when
    `|clean_metric - corrupted_metric| < min_gap` to prevent denominator explosion.
    """
    delta = float(patched_metric - corrupted_metric)
    gap = float(clean_metric - corrupted_metric)
    if not (math.isfinite(delta) and math.isfinite(gap)):
        return None, 0.0
    if abs(gap) < min_gap:
        return None, delta
    return float(delta / gap), delta


def summarize_component_scores(
    component: str,
    layer: int,
    head: int | None,
    component_type: Literal["attn_out", "mlp_out", "head_z"],
    restorations: Sequence[float],
    deltas: Sequence[float],
    n_dropped: int = 0,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ComponentPatchingStats:
    """Summarize per-pair patching scores using robust statistics and bootstrap median CI."""
    r_arr = np.asarray([v for v in restorations if math.isfinite(v)], dtype=np.float64)
    d_arr = np.asarray([v for v in deltas if math.isfinite(v)], dtype=np.float64)
    n_valid = int(r_arr.size)

    if n_valid == 0:
        return ComponentPatchingStats(
            component=component,
            layer=layer,
            head=head,
            component_type=component_type,
            n_valid=0,
            n_dropped_small_gap=n_dropped,
            median_restoration=0.0,
            iqr_restoration=0.0,
            trimmed_mean_restoration=0.0,
            mean_restoration=0.0,
            std_restoration=0.0,
            ci_lower=0.0,
            ci_upper=0.0,
            median_delta_logprob=float(np.median(d_arr)) if d_arr.size else 0.0,
            mean_delta_logprob=float(np.mean(d_arr)) if d_arr.size else 0.0,
        )

    median_r = float(np.median(r_arr))
    q25, q75 = np.percentile(r_arr, [25.0, 75.0])
    iqr_r = float(q75 - q25)
    trimmed_r = float(trim_mean(r_arr, proportiontocut=0.1))
    mean_r = float(np.mean(r_arr))
    std_r = float(np.std(r_arr, ddof=1)) if n_valid > 1 else 0.0

    if n_valid == 1 or n_bootstrap <= 0:
        ci_lower, ci_upper = median_r, median_r
    else:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n_valid, size=(n_bootstrap, n_valid))
        boot_medians = np.median(r_arr[indices], axis=1)
        ci_lower = float(np.percentile(boot_medians, 2.5))
        ci_upper = float(np.percentile(boot_medians, 97.5))

    return ComponentPatchingStats(
        component=component,
        layer=layer,
        head=head,
        component_type=component_type,
        n_valid=n_valid,
        n_dropped_small_gap=n_dropped,
        median_restoration=median_r,
        iqr_restoration=iqr_r,
        trimmed_mean_restoration=trimmed_r,
        mean_restoration=mean_r,
        std_restoration=std_r,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        median_delta_logprob=float(np.median(d_arr)) if d_arr.size else 0.0,
        mean_delta_logprob=float(np.mean(d_arr)) if d_arr.size else 0.0,
    )
