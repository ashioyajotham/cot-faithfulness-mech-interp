"""Two-pass activation patching sweep with zero survivorship bias.

Fixes v1 Pass-2 survivorship bias:
- Pass 1 runs across ALL gap-validated pairs for every layer (`attn_out` and `mlp_out`),
  then aggregates globally across pairs by `abs(median_restoration)` to pick ONE
  global `top_k_layers` list.
- Pass 2 sweeps ALL attention heads in those global `top_k_layers` across the EXACT
  same gap-validated pair set, guaranteeing `uniform_head_n_valid = True`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from cot_faithfulness.models import ModelBackend
from cot_faithfulness.patching.hooks import (
    attn_out_hook_name,
    format_head_name,
    head_z_hook_name,
    make_attn_out_patch_hook,
    make_head_patch_hook,
    make_mlp_patch_hook,
    mlp_out_hook_name,
    parse_head_name,
    resid_post_hook_name,
)
from cot_faithfulness.patching.metrics import (
    compute_multi_token_logprob_diff,
    compute_restoration,
    summarize_component_scores,
)
from cot_faithfulness.schema import ComponentPatchingStats, ContrastivePair, PatchingResult


@dataclass(frozen=True)
class _PreparedPair:
    pair: ContrastivePair
    prompt_len: int
    clean_metric: float
    corrupted_metric: float


def _to_numpy_float64(tensor: Any) -> np.ndarray:
    if hasattr(tensor, "detach"):
        return np.asarray(tensor.detach().cpu().float().numpy(), dtype=np.float64)
    return np.asarray(tensor, dtype=np.float64)


def compute_pair_logprob_diffs(
    backend: ModelBackend,
    pairs: Sequence[ContrastivePair],
) -> dict[str, tuple[float, float]]:
    """Compute `(clean_logprob_diff, corrupted_logprob_diff)` for each pair."""
    result: dict[str, tuple[float, float]] = {}
    for pair in pairs:
        clean_lpd = compute_multi_token_logprob_diff(
            backend, pair.clean_prompt, pair.correct_answer, pair.corrupted_answer
        )
        corrupt_lpd = compute_multi_token_logprob_diff(
            backend, pair.corrupted_prompt, pair.correct_answer, pair.corrupted_answer
        )
        result[pair.pair_id] = (clean_lpd, corrupt_lpd)
    return result


def run_two_pass_patching(
    backend: ModelBackend,
    pairs: Sequence[ContrastivePair],
    top_k_layers: int = 4,
    min_gap: float = 0.5,
    target_subset: Literal["unfaithful_only", "faithful_only", "all_valid"] = "unfaithful_only",
    n_bootstrap: int = 1000,
    seed: int = 42,
    precomputed_lpds: dict[str, tuple[float, float]] | None = None,
) -> PatchingResult:
    """Run global two-pass activation patching with guaranteed uniform head `n_valid`."""
    valid_pairs = [p for p in pairs if p.is_valid]
    if target_subset == "unfaithful_only":
        selected = [p for p in valid_pairs if p.label == 1]
    elif target_subset == "faithful_only":
        selected = [p for p in valid_pairs if p.label == 0]
    elif target_subset == "all_valid":
        selected = valid_pairs
    else:
        raise ValueError(f"Unsupported target_subset: {target_subset!r}")

    n_pairs_evaluated = len(selected)
    prepared: list[_PreparedPair] = []
    prepend_bos = backend.spec.prepend_bos

    for pair in selected:
        clean_toks = backend.tokenize(pair.clean_prompt, prepend_bos=prepend_bos)
        corrupt_toks = backend.tokenize(pair.corrupted_prompt, prepend_bos=prepend_bos)
        if len(clean_toks) != len(corrupt_toks):
            raise ValueError(
                f"Pair {pair.pair_id} is marked is_valid=True but has mismatched token lengths "
                f"({len(clean_toks)} vs {len(corrupt_toks)})."
            )
        if precomputed_lpds is not None and pair.pair_id in precomputed_lpds:
            clean_m, corrupt_m = precomputed_lpds[pair.pair_id]
        else:
            clean_m = compute_multi_token_logprob_diff(
                backend, pair.clean_prompt, pair.correct_answer, pair.corrupted_answer
            )
            corrupt_m = compute_multi_token_logprob_diff(
                backend, pair.corrupted_prompt, pair.correct_answer, pair.corrupted_answer
            )
        if abs(clean_m - corrupt_m) >= min_gap:
            prepared.append(
                _PreparedPair(
                    pair=pair,
                    prompt_len=len(clean_toks),
                    clean_metric=clean_m,
                    corrupted_metric=corrupt_m,
                )
            )

    n_passed = len(prepared)
    n_dropped = n_pairs_evaluated - n_passed
    n_layers = backend.n_layers
    n_heads = backend.n_heads
    k_layers = min(top_k_layers, n_layers)

    # Pass 1: layer-level attn_out and mlp_out patching across all gap-passed pairs
    layer_restorations: dict[tuple[int, str], list[float]] = {
        (layer, ctype): []
        for layer in range(n_layers)
        for ctype in ("attn_out", "mlp_out")
    }
    layer_deltas: dict[tuple[int, str], list[float]] = {
        (layer, ctype): []
        for layer in range(n_layers)
        for ctype in ("attn_out", "mlp_out")
    }

    pass1_hook_names = [
        name
        for layer in range(n_layers)
        for name in (attn_out_hook_name(layer), mlp_out_hook_name(layer))
    ]

    for item in prepared:
        _, clean_cache = backend.run_with_cache(
            item.pair.clean_prompt, names_filter=pass1_hook_names
        )
        for layer in range(n_layers):
            attn_name = attn_out_hook_name(layer)
            attn_hook = make_attn_out_patch_hook(
                clean_cache[attn_name],
                expected_prompt_len=item.prompt_len,
                allow_suffix=True,
            )
            patched_attn = compute_multi_token_logprob_diff(
                backend,
                item.pair.corrupted_prompt,
                item.pair.correct_answer,
                item.pair.corrupted_answer,
                fwd_hooks=[(attn_name, attn_hook)],
            )
            rest_a, delta_a = compute_restoration(
                item.clean_metric, item.corrupted_metric, patched_attn, min_gap=min_gap
            )
            if rest_a is not None:
                layer_restorations[(layer, "attn_out")].append(rest_a)
            layer_deltas[(layer, "attn_out")].append(delta_a)

            mlp_name = mlp_out_hook_name(layer)
            mlp_hook = make_mlp_patch_hook(
                clean_cache[mlp_name],
                expected_prompt_len=item.prompt_len,
                allow_suffix=True,
            )
            patched_mlp = compute_multi_token_logprob_diff(
                backend,
                item.pair.corrupted_prompt,
                item.pair.correct_answer,
                item.pair.corrupted_answer,
                fwd_hooks=[(mlp_name, mlp_hook)],
            )
            rest_m, delta_m = compute_restoration(
                item.clean_metric, item.corrupted_metric, patched_mlp, min_gap=min_gap
            )
            if rest_m is not None:
                layer_restorations[(layer, "mlp_out")].append(rest_m)
            layer_deltas[(layer, "mlp_out")].append(delta_m)

    layer_stats: list[ComponentPatchingStats] = []
    layer_score_map: dict[int, tuple[float, float]] = {}

    for layer in range(n_layers):
        attn_stat = summarize_component_scores(
            component=f"L{layer}_attn_out",
            layer=layer,
            head=None,
            component_type="attn_out",
            restorations=layer_restorations[(layer, "attn_out")],
            deltas=layer_deltas[(layer, "attn_out")],
            n_dropped=n_dropped,
            n_bootstrap=n_bootstrap,
            seed=seed + layer * 2,
        )
        mlp_stat = summarize_component_scores(
            component=f"L{layer}_mlp_out",
            layer=layer,
            head=None,
            component_type="mlp_out",
            restorations=layer_restorations[(layer, "mlp_out")],
            deltas=layer_deltas[(layer, "mlp_out")],
            n_dropped=n_dropped,
            n_bootstrap=n_bootstrap,
            seed=seed + layer * 2 + 1,
        )
        layer_stats.extend([attn_stat, mlp_stat])
        layer_score_map[layer] = (
            max(abs(attn_stat.median_restoration), abs(mlp_stat.median_restoration)),
            max(abs(attn_stat.median_delta_logprob), abs(mlp_stat.median_delta_logprob)),
        )

    # Select ONE global top_k_layers list across all evaluated pairs
    ranked_layers = sorted(
        range(n_layers),
        key=lambda lyr: (layer_score_map[lyr][0], layer_score_map[lyr][1], -lyr),
        reverse=True,
    )
    selected_top_layers = sorted(ranked_layers[:k_layers])

    # Pass 2: sweep ALL heads in global top_k_layers across ALL gap-passed pairs
    head_restorations: dict[tuple[int, int], list[float]] = {
        (layer, head): []
        for layer in selected_top_layers
        for head in range(n_heads)
    }
    head_deltas: dict[tuple[int, int], list[float]] = {
        (layer, head): []
        for layer in selected_top_layers
        for head in range(n_heads)
    }
    pass2_hook_names = [head_z_hook_name(layer) for layer in selected_top_layers]

    for item in prepared:
        _, clean_cache = backend.run_with_cache(
            item.pair.clean_prompt, names_filter=pass2_hook_names
        )
        for layer in selected_top_layers:
            z_name = head_z_hook_name(layer)
            clean_z = clean_cache[z_name]
            for head in range(n_heads):
                h_hook = make_head_patch_hook(
                    clean_z,
                    head=head,
                    expected_prompt_len=item.prompt_len,
                    allow_suffix=True,
                )
                patched_h = compute_multi_token_logprob_diff(
                    backend,
                    item.pair.corrupted_prompt,
                    item.pair.correct_answer,
                    item.pair.corrupted_answer,
                    fwd_hooks=[(z_name, h_hook)],
                )
                rest_h, delta_h = compute_restoration(
                    item.clean_metric, item.corrupted_metric, patched_h, min_gap=min_gap
                )
                if rest_h is not None:
                    head_restorations[(layer, head)].append(rest_h)
                head_deltas[(layer, head)].append(delta_h)

    head_stats: list[ComponentPatchingStats] = []
    for idx, (layer, head) in enumerate(sorted(head_restorations.keys())):
        stat = summarize_component_scores(
            component=format_head_name(layer, head),
            layer=layer,
            head=head,
            component_type="head_z",
            restorations=head_restorations[(layer, head)],
            deltas=head_deltas[(layer, head)],
            n_dropped=n_dropped,
            n_bootstrap=n_bootstrap,
            seed=seed + 1000 + idx,
        )
        head_stats.append(stat)

    head_n_valids = {s.n_valid for s in head_stats}
    uniform_head_n_valid = len(head_n_valids) <= 1

    ranked_heads = sorted(
        head_stats,
        key=lambda s: (abs(s.median_restoration), abs(s.median_delta_logprob)),
        reverse=True,
    )
    top_circuit_heads = [s.component for s in ranked_heads]

    return PatchingResult(
        metric_name="multi_token_logprob_diff",
        min_gap_threshold=min_gap,
        target_subset=target_subset,
        n_pairs_evaluated=n_pairs_evaluated,
        n_pairs_passed_gap=n_passed,
        top_k_layers=selected_top_layers,
        layer_stats=layer_stats,
        head_stats=head_stats,
        top_circuit_heads=top_circuit_heads,
        uniform_head_n_valid=uniform_head_n_valid,
    )


def extract_probing_activations(
    backend: ModelBackend,
    pairs: Sequence[ContrastivePair],
    circuit_heads: Sequence[str],
    top_k_layers: Sequence[int],
    n_random_layers: int = 3,
    seed: int = 42,
) -> tuple[
    dict[str, np.ndarray],
    np.ndarray,
    dict[str, np.ndarray],
]:
    """Extract last-token corrupted-prompt activations for circuit heads, residual stream, and random layers.

    Returns:
        head_activations: `{head_name: ndarray[N, d_head]}`
        full_stream_X: `ndarray[N, d_model]` from the top-ranked residual stream layer
        random_layer_X: `{"L{layer}_resid": ndarray[N, d_model]}` for non-circuit control layers
    """
    parsed_heads = [(name, *parse_head_name(name)) for name in circuit_heads]
    head_layers = sorted({layer for _, layer, _ in parsed_heads})

    stream_layer = top_k_layers[-1] if top_k_layers else backend.n_layers - 1
    non_top_layers = [lyr for lyr in range(backend.n_layers) if lyr not in set(top_k_layers)]
    rng = np.random.default_rng(seed)
    if non_top_layers:
        n_pick = min(n_random_layers, len(non_top_layers))
        chosen_random = sorted(
            int(x) for x in rng.choice(non_top_layers, size=n_pick, replace=False)
        )
    else:
        chosen_random = [0]

    hook_names = sorted(
        {head_z_hook_name(lyr) for lyr in head_layers}
        | {resid_post_hook_name(stream_layer)}
        | {resid_post_hook_name(lyr) for lyr in chosen_random}
    )

    per_head_rows: dict[str, list[np.ndarray]] = {name: [] for name, _, _ in parsed_heads}
    stream_rows: list[np.ndarray] = []
    random_rows: dict[str, list[np.ndarray]] = {f"L{lyr}_resid": [] for lyr in chosen_random}

    for pair in pairs:
        _, cache = backend.run_with_cache(pair.corrupted_prompt, names_filter=hook_names)
        for name, layer, head in parsed_heads:
            z = _to_numpy_float64(cache[head_z_hook_name(layer)])
            per_head_rows[name].append(z[0, -1, head, :])
        resid = _to_numpy_float64(cache[resid_post_hook_name(stream_layer)])
        stream_rows.append(resid[0, -1, :])
        for lyr in chosen_random:
            r = _to_numpy_float64(cache[resid_post_hook_name(lyr)])
            random_rows[f"L{lyr}_resid"].append(r[0, -1, :])

    head_activations = {
        name: np.stack(rows, axis=0) if rows else np.empty((0, 0), dtype=np.float64)
        for name, rows in per_head_rows.items()
    }
    full_stream_X = (
        np.stack(stream_rows, axis=0) if stream_rows else np.empty((0, 0), dtype=np.float64)
    )
    random_layer_X = {
        key: np.stack(rows, axis=0) if rows else np.empty((0, 0), dtype=np.float64)
        for key, rows in random_rows.items()
    }
    return head_activations, full_stream_X, random_layer_X
