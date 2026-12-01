"""Regression & invariant tests for activation patching hooks, metrics, and two-pass sweep."""

from __future__ import annotations

import numpy as np
import pytest

from cot_faithfulness.patching import (
    compute_multi_token_logprob_diff,
    compute_restoration,
    extract_probing_activations,
    make_attn_out_patch_hook,
    make_head_patch_hook,
    make_mean_ablation_hook,
    make_mlp_patch_hook,
    make_zero_ablation_hook,
    parse_head_name,
    run_ablation_localization,
    run_two_pass_patching,
    summarize_component_scores,
)
from cot_faithfulness.tasks import ArithmeticTask
from tests.conftest import MockModelBackend


def test_hooks_validate_sequence_length_strictly() -> None:
    """Regression test for v1 Bug #9 (explicit ValueError on sequence length mismatch)."""
    clean_z = np.ones((1, 10, 4, 8), dtype=np.float64)
    target_wrong_len = np.zeros((1, 12, 4, 8), dtype=np.float64)
    target_shorter = np.zeros((1, 8, 4, 8), dtype=np.float64)

    strict_hook = make_head_patch_hook(clean_z, head=1, allow_suffix=False)
    with pytest.raises(ValueError, match="Sequence length mismatch"):
        strict_hook(target_wrong_len, None)

    suffix_hook = make_head_patch_hook(clean_z, head=1, allow_suffix=True)
    with pytest.raises(ValueError, match="Sequence length mismatch"):
        suffix_hook(target_shorter, None)

    # Suffix patching succeeds cleanly when target >= src_len and patches only [:src_len]
    patched = suffix_hook(target_wrong_len, None)
    assert np.allclose(patched[:, :10, 1, :], 1.0)
    assert np.allclose(patched[:, 10:, 1, :], 0.0)
    assert np.allclose(patched[:, :, 0, :], 0.0)

    # MLP and attn_out hooks also reject length mismatch
    clean_3d = np.ones((1, 10, 32), dtype=np.float64)
    bad_3d = np.zeros((1, 9, 32), dtype=np.float64)
    with pytest.raises(ValueError, match="Sequence length mismatch"):
        make_mlp_patch_hook(clean_3d)(bad_3d, None)
    with pytest.raises(ValueError, match="Sequence length mismatch"):
        make_attn_out_patch_hook(clean_3d)(bad_3d, None)


def test_ablation_hooks_zero_and_mean() -> None:
    act = np.ones((1, 5, 4, 8), dtype=np.float64)
    zeroed = make_zero_ablation_hook(2)(act, None)
    assert np.allclose(zeroed[:, :, 2, :], 0.0)
    assert np.allclose(zeroed[:, :, 1, :], 1.0)

    mean_vec = np.arange(8, dtype=np.float64)
    mean_abl = make_mean_ablation_hook(1, mean_vec)(act, None)
    assert np.allclose(mean_abl[0, 3, 1, :], mean_vec)
    assert np.allclose(mean_abl[:, :, 0, :], 1.0)
    assert parse_head_name("L4H2") == (4, 2)


def test_multi_token_logprob_diff_scores_all_answer_tokens(mock_backend: MockModelBackend) -> None:
    """Regression test for v1 Bug #6 (multi-token answers sharing prefix tokens)."""
    task = ArithmeticTask()
    pair = task.generate_pairs(n_pairs=1, seed=42)[0]

    # Verify the tokenizer splits multi-digit answers into multiple tokens
    ans_tokens = mock_backend.tokenize(f" {pair.correct_answer}", prepend_bos=False)
    assert len(ans_tokens) >= 2

    clean_lpd = compute_multi_token_logprob_diff(
        mock_backend, pair.clean_prompt, pair.correct_answer, pair.corrupted_answer
    )
    corrupt_lpd = compute_multi_token_logprob_diff(
        mock_backend, pair.corrupted_prompt, pair.correct_answer, pair.corrupted_answer
    )
    # Clean strongly prefers correct_answer; corrupted strongly prefers corrupted_answer
    assert clean_lpd > 2.0
    assert corrupt_lpd < -2.0


def test_restoration_min_gap_and_robust_outlier_summary() -> None:
    """Regression test for v1 Bug #7 (min_gap denominator protection & median vs mean outliers)."""
    # Small denominator gap is dropped cleanly
    rest, delta = compute_restoration(clean_metric=1.0, corrupted_metric=0.8, patched_metric=1.2, min_gap=0.5)
    assert rest is None
    assert delta == pytest.approx(0.4)

    # Normal gap produces exact restoration
    rest2, delta2 = compute_restoration(clean_metric=4.0, corrupted_metric=-4.0, patched_metric=0.0, min_gap=0.5)
    assert rest2 == pytest.approx(0.5)
    assert delta2 == pytest.approx(4.0)

    # Extreme outlier blows up mean, while median & trimmed mean stay robust
    values = [0.40, 0.42, 0.45, 0.48, 0.50, 0.52, 0.55, 0.58, 0.60, 50.0]
    stats = summarize_component_scores(
        component="L3H1",
        layer=3,
        head=1,
        component_type="head_z",
        restorations=values,
        deltas=values,
        n_dropped=2,
        n_bootstrap=500,
        seed=42,
    )
    assert stats.n_valid == 10
    assert stats.n_dropped_small_gap == 2
    assert stats.mean_restoration > 5.0
    assert 0.45 <= stats.median_restoration <= 0.55
    assert stats.trimmed_mean_restoration < 1.0
    assert stats.ci_lower <= stats.median_restoration <= stats.ci_upper


def test_two_pass_patching_identifies_ground_truth_circuit_and_uniform_n_valid(
    mock_backend: MockModelBackend,
) -> None:
    """Regression test for v1 Bug #8 (Pass-2 global top-k layers & uniform n_valid)."""
    task = ArithmeticTask()
    pairs = task.evaluate_pairs_behaviorally(task.generate_pairs(n_pairs=40, seed=42), mock_backend)

    result = run_two_pass_patching(
        backend=mock_backend,
        pairs=pairs,
        top_k_layers=2,
        min_gap=0.5,
        target_subset="unfaithful_only",
        n_bootstrap=300,
        seed=42,
    )

    assert result.uniform_head_n_valid is True
    assert result.n_pairs_passed_gap == result.n_pairs_evaluated
    assert result.n_pairs_passed_gap > 0
    # Ground-truth causal layers 3 and 4 MUST be selected
    assert set(result.top_k_layers) == {3, 4}
    # Every head in Pass 2 must have the exact same n_valid
    n_valids = {s.n_valid for s in result.head_stats}
    assert n_valids == {result.n_pairs_passed_gap}
    # Ground-truth heads L3H1 (0.65) and L4H2 (0.35) MUST be ranked #1 and #2!
    assert result.top_circuit_heads[0] == "L3H1"
    assert result.top_circuit_heads[1] == "L4H2"

    by_name = {s.component: s for s in result.head_stats}
    assert by_name["L3H1"].median_restoration == pytest.approx(0.65, abs=0.1)
    assert by_name["L4H2"].median_restoration == pytest.approx(0.35, abs=0.1)
    assert abs(by_name["L3H0"].median_restoration) < 0.1


def test_patching_sparse_top_k_heads_cap_zero_gap_and_ablation_localization(
    mock_backend: MockModelBackend,
) -> None:
    """Verify top_k_heads cap, non-vacuous uniform_head_n_valid, causal layer order, and ablation localization."""
    task = ArithmeticTask()
    pairs = task.evaluate_pairs_behaviorally(task.generate_pairs(n_pairs=30, seed=7), mock_backend)

    # Sparse top_k_heads cap: head_stats retains all 8 Pass-2 heads, top_circuit_heads capped to 3
    capped = run_two_pass_patching(
        backend=mock_backend,
        pairs=pairs,
        top_k_layers=2,
        top_k_heads=3,
        min_gap=0.5,
        target_subset="unfaithful_only",
        n_bootstrap=100,
        seed=7,
    )
    assert len(capped.head_stats) == 8
    assert len(capped.top_circuit_heads) == 3
    assert capped.top_circuit_heads[:2] == ["L3H1", "L4H2"]
    # top_k_layers preserves causal ranking order: layer 3 (0.65) before layer 4 (0.35)
    assert capped.top_k_layers == [3, 4]

    # When zero pairs pass min_gap, uniform_head_n_valid MUST be False (never vacuously True!)
    zero_pass = run_two_pass_patching(
        backend=mock_backend,
        pairs=pairs,
        top_k_layers=2,
        min_gap=1000.0,
        target_subset="unfaithful_only",
        n_bootstrap=50,
        seed=7,
    )
    assert zero_pass.n_pairs_passed_gap == 0
    assert zero_pass.uniform_head_n_valid is False

    # extract_probing_activations handles full-layer coverage gracefully (empty random_layer_X)
    valid = [p for p in pairs if p.is_valid]
    _, full_X_order, rand_all = extract_probing_activations(
        backend=mock_backend,
        pairs=valid[:5],
        circuit_heads=["L3H1", "L4H2"],
        top_k_layers=list(range(mock_backend.n_layers)),
        n_random_layers=3,
        seed=7,
    )
    assert full_X_order.shape == (5, mock_backend.d_model)
    assert rand_all == {}

    # extract_probing_activations picks top_k_layers[0] (causal #1) rather than deepest ascending layer
    _, full_first, _ = extract_probing_activations(
        backend=mock_backend,
        pairs=valid[:4],
        circuit_heads=["L3H1"],
        top_k_layers=[3, 4],
        n_random_layers=1,
        seed=7,
    )
    _, cache0 = mock_backend.run_with_cache(valid[0].corrupted_prompt, names_filter=["blocks.3.hook_resid_post"])
    assert np.allclose(full_first[0], cache0["blocks.3.hook_resid_post"][0, -1, :])

    # Direct mean-ablation localization identifies L3H1 & L4H2 as the top causal heads
    abl_stats = run_ablation_localization(
        backend=mock_backend,
        pairs=pairs,
        layers=[3, 4],
        target_subset="unfaithful_only",
        n_bootstrap=100,
        seed=7,
    )
    assert len(abl_stats) == 8
    assert [s.component for s in abl_stats[:2]] == ["L3H1", "L4H2"]
