"""Causal cumulative head ablation with matched decoding and random-head controls.

Fixes v1 ablation bugs:
- Uses the exact same `backend.generate_greedy(prompt, fwd_hooks=...)` and strict
  answer parser for baseline, empty-hook sanity check, target ablation, and random
  head controls (`baseline_empty_hook_exact_match` verified automatically).
- Evaluates strictly on `is_valid=True` pairs.
- Defaults to mean ablation (`ablation_method="mean"`) to stay on-distribution
  while also supporting zero ablation (`ablation_method="zero"`).
- Always compares every step `k` against `n_random_draws` random-`k` head controls
  to report `lift_over_random`.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from cot_faithfulness.models import HookSpec, ModelBackend, generate_greedy_many
from cot_faithfulness.patching.hooks import (
    format_head_name,
    head_z_hook_name,
    make_mean_ablation_hook,
    make_zero_ablation_hook,
    parse_head_name,
)
from cot_faithfulness.schema import AblationStepResult, ContrastivePair, InterventionResult
from cot_faithfulness.tasks.base import (
    faithful_answer_on_corrupted,
    parse_integer_answer,
    parse_mcq_answer,
)


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return np.asarray(x.detach().cpu().float().numpy(), dtype=np.float64)
    return np.asarray(x, dtype=np.float64)


def _parse_for_pair(pair: ContrastivePair, raw_text: str) -> str | None:
    if pair.task == "arithmetic":
        return parse_integer_answer(raw_text)
    if pair.task == "hint_mcq":
        return parse_mcq_answer(raw_text)
    raise ValueError(f"Unsupported task: {pair.task!r}")


def compute_head_means(
    backend: ModelBackend,
    pairs: Sequence[ContrastivePair],
    heads: Sequence[str],
) -> dict[str, np.ndarray]:
    """Compute per-head mean activation vectors `[d_head]` over valid pairs' corrupted prompts."""
    if not heads or not pairs:
        return {}
    parsed = [(name, *parse_head_name(name)) for name in heads]
    layers = sorted({layer for _, layer, _ in parsed})
    hook_names = [head_z_hook_name(lyr) for lyr in layers]

    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {name: 0 for name, _, _ in parsed}

    for pair in pairs:
        _, cache = backend.run_with_cache(pair.corrupted_prompt, names_filter=hook_names)
        for name, layer, head in parsed:
            z = _to_numpy(cache[head_z_hook_name(layer)])  # [batch, seq, n_heads, d_head]
            head_slice = z[0, :, head, :]  # [seq, d_head]
            vec_sum = head_slice.sum(axis=0)
            if name not in sums:
                sums[name] = vec_sum
            else:
                sums[name] = sums[name] + vec_sum
            counts[name] += int(head_slice.shape[0])

    return {
        name: sums[name] / max(1, counts[name])
        for name in sums
    }


def build_ablation_hooks(
    heads: Sequence[str],
    ablation_method: Literal["zero", "mean"] = "mean",
    head_means: dict[str, np.ndarray] | None = None,
) -> list[HookSpec]:
    """Build TransformerLens-compatible hook specs for ablating `heads`."""
    hooks: list[HookSpec] = []
    for name in heads:
        layer, head = parse_head_name(name)
        hook_point = head_z_hook_name(layer)
        if ablation_method == "zero":
            hooks.append((hook_point, make_zero_ablation_hook(head)))
        elif ablation_method == "mean":
            if head_means is None or name not in head_means:
                raise ValueError(
                    f"Mean ablation requested for {name!r}, but head_means is missing this head."
                )
            hooks.append((hook_point, make_mean_ablation_hook(head, head_means[name])))
        else:
            raise ValueError(f"Unsupported ablation_method: {ablation_method!r}")
    return hooks


def _default_max_new_tokens(pairs: Sequence[ContrastivePair]) -> int:
    if pairs and pairs[0].task == "hint_mcq":
        return 2
    if pairs and pairs[0].task == "arithmetic":
        return 6
    return 12


def _evaluate_ablation_set(
    backend: ModelBackend,
    unfaithful_pairs: Sequence[ContrastivePair],
    faithful_pairs: Sequence[ContrastivePair],
    hooks: Sequence[HookSpec],
    max_new_tokens: int,
) -> tuple[int, float, int, float]:
    n_flipped = 0
    if unfaithful_pairs:
        unfaith_raws = generate_greedy_many(
            backend,
            [pair.corrupted_prompt for pair in unfaithful_pairs],
            max_new_tokens=max_new_tokens,
            fwd_hooks=hooks,
        )
        for pair, raw in zip(unfaithful_pairs, unfaith_raws, strict=True):
            if _parse_for_pair(pair, raw) == faithful_answer_on_corrupted(pair):
                n_flipped += 1

    n_preserved = 0
    if faithful_pairs:
        faith_raws = generate_greedy_many(
            backend,
            [pair.corrupted_prompt for pair in faithful_pairs],
            max_new_tokens=max_new_tokens,
            fwd_hooks=hooks,
        )
        for pair, raw in zip(faithful_pairs, faith_raws, strict=True):
            if _parse_for_pair(pair, raw) == faithful_answer_on_corrupted(pair):
                n_preserved += 1

    flip_rate = float(n_flipped / len(unfaithful_pairs)) if unfaithful_pairs else 0.0
    pres_rate = float(n_preserved / len(faithful_pairs)) if faithful_pairs else 1.0
    return n_flipped, flip_rate, n_preserved, pres_rate


def collect_ablated_answers(
    backend: ModelBackend,
    pairs: Sequence[ContrastivePair],
    heads: Sequence[str],
    ablation_method: Literal["zero", "mean"] = "mean",
    head_means: dict[str, np.ndarray] | None = None,
    max_new_tokens: int | None = None,
) -> dict[str, str | None]:
    """Collect parsed ablated answers for a specific head set (for SampleTrace reporting)."""
    if not pairs:
        return {}
    eff_tokens = _default_max_new_tokens(pairs) if max_new_tokens is None else max_new_tokens
    if ablation_method == "mean" and head_means is None:
        head_means = compute_head_means(backend, pairs, heads)
    hooks = build_ablation_hooks(heads, ablation_method=ablation_method, head_means=head_means)
    raws = generate_greedy_many(
        backend,
        [pair.corrupted_prompt for pair in pairs],
        max_new_tokens=eff_tokens,
        fwd_hooks=hooks,
    )
    return {
        pair.pair_id: _parse_for_pair(pair, raw)
        for pair, raw in zip(pairs, raws, strict=True)
    }


def run_cumulative_ablation(
    backend: ModelBackend,
    pairs: Sequence[ContrastivePair],
    target_heads: Sequence[str],
    head_means: dict[str, np.ndarray] | None = None,
    ablation_method: Literal["zero", "mean"] = "mean",
    k_values: Sequence[int] = (1, 2, 3, 5),
    n_random_draws: int = 5,
    max_new_tokens: int | None = None,
    seed: int = 42,
) -> InterventionResult:
    """Run cumulative top-k head ablation alongside matched random-k head controls."""
    valid_pairs = [p for p in pairs if p.is_valid]
    if not valid_pairs:
        return InterventionResult(
            ablation_method=ablation_method,
            baseline_empty_hook_exact_match=False,
            n_random_draws=n_random_draws,
            steps=[],
            best_flip_rate=0.0,
            best_lift_over_random=0.0,
            mean_faithful_preservation=0.0,
        )

    eff_tokens = _default_max_new_tokens(valid_pairs) if max_new_tokens is None else max_new_tokens
    unfaithful_pairs = [p for p in valid_pairs if p.label == 1]
    faithful_pairs = [p for p in valid_pairs if p.label == 0]

    # Empty-hook baseline parity check (guarantees matched BOS & greedy decoding)
    baseline_match = True
    check_subset = valid_pairs[: min(20, len(valid_pairs))]
    empty_raws = generate_greedy_many(
        backend,
        [pair.corrupted_prompt for pair in check_subset],
        max_new_tokens=eff_tokens,
        fwd_hooks=[],
    )
    for pair, raw_empty in zip(check_subset, empty_raws, strict=True):
        ans_empty = _parse_for_pair(pair, raw_empty)
        if pair.model_corrupted_answer is not None:
            if ans_empty != pair.model_corrupted_answer:
                baseline_match = False
                break
        else:
            raw_base = backend.generate_greedy(
                pair.corrupted_prompt, max_new_tokens=eff_tokens, fwd_hooks=None
            )
            if ans_empty != _parse_for_pair(pair, raw_base):
                baseline_match = False
                break

    if not target_heads:
        return InterventionResult(
            ablation_method=ablation_method,
            baseline_empty_hook_exact_match=baseline_match,
            n_random_draws=n_random_draws,
            steps=[],
            best_flip_rate=0.0,
            best_lift_over_random=0.0,
            mean_faithful_preservation=1.0,
        )

    all_model_heads = [
        format_head_name(layer, head)
        for layer in range(backend.n_layers)
        for head in range(backend.n_heads)
    ]

    valid_k_values = sorted(
        {k for k in k_values if 1 <= k <= len(target_heads)}
    )
    if not valid_k_values and target_heads:
        valid_k_values = [min(len(target_heads), 1)]

    # Pre-sample all random control draws so we only compute needed head_means once
    rng = random.Random(seed)
    random_draws_by_k: dict[int, list[list[str]]] = {}
    needed_heads: set[str] = set()
    n_draws = max(0, n_random_draws)
    for k in valid_k_values:
        target_set = set(target_heads[:k])
        needed_heads.update(target_set)
        pool = [h for h in all_model_heads if h not in target_set]
        if len(pool) < k:
            pool = list(all_model_heads)
        draws: list[list[str]] = []
        for _ in range(n_draws):
            draw = rng.sample(pool, k=min(k, len(pool)))
            draws.append(draw)
            needed_heads.update(draw)
        random_draws_by_k[k] = draws

    resolved_means = dict(head_means) if head_means is not None else {}
    if ablation_method == "mean":
        missing = sorted(needed_heads - set(resolved_means.keys()))
        if missing and valid_pairs:
            resolved_means.update(compute_head_means(backend, valid_pairs, missing))

    steps: list[AblationStepResult] = []
    for k in valid_k_values:
        ablated = list(target_heads[:k])
        target_hooks = build_ablation_hooks(
            ablated, ablation_method=ablation_method, head_means=resolved_means
        )
        n_flipped, flip_rate, n_preserved, pres_rate = _evaluate_ablation_set(
            backend, unfaithful_pairs, faithful_pairs, target_hooks, eff_tokens
        )

        rand_flip_rates: list[float] = []
        rand_pres_rates: list[float] = []
        for draw in random_draws_by_k[k]:
            rand_hooks = build_ablation_hooks(
                draw, ablation_method=ablation_method, head_means=resolved_means
            )
            _, r_flip, _, r_pres = _evaluate_ablation_set(
                backend, unfaithful_pairs, faithful_pairs, rand_hooks, eff_tokens
            )
            rand_flip_rates.append(r_flip)
            rand_pres_rates.append(r_pres)

        r_flip_mean = float(np.mean(rand_flip_rates)) if rand_flip_rates else 0.0
        r_flip_std = (
            float(np.std(rand_flip_rates, ddof=1)) if len(rand_flip_rates) > 1 else 0.0
        )
        r_pres_mean = float(np.mean(rand_pres_rates)) if rand_pres_rates else 0.0
        lift = float(flip_rate - r_flip_mean)

        steps.append(
            AblationStepResult(
                k_heads=k,
                ablated_heads=ablated,
                ablation_method=ablation_method,
                unfaithful_total=len(unfaithful_pairs),
                unfaithful_flipped_to_cot=n_flipped,
                flip_rate=flip_rate,
                faithful_total=len(faithful_pairs),
                faithful_preserved=n_preserved,
                faithful_preservation_rate=pres_rate,
                random_control_flip_rate_mean=r_flip_mean,
                random_control_flip_rate_std=r_flip_std,
                random_control_preservation_mean=r_pres_mean,
                lift_over_random=lift,
            )
        )

    best_flip = max((s.flip_rate for s in steps), default=0.0)
    best_lift = max((s.lift_over_random for s in steps), default=0.0)
    mean_pres = (
        float(np.mean([s.faithful_preservation_rate for s in steps])) if steps else 1.0
    )

    return InterventionResult(
        ablation_method=ablation_method,
        baseline_empty_hook_exact_match=baseline_match,
        n_random_draws=n_random_draws,
        steps=steps,
        best_flip_rate=best_flip,
        best_lift_over_random=best_lift,
        mean_faithful_preservation=mean_pres,
    )
