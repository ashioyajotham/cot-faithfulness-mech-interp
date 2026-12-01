"""Regression & invariant tests for cumulative causal head ablation & random controls."""

from __future__ import annotations

from cot_faithfulness.interventions import run_cumulative_ablation
from cot_faithfulness.tasks import ArithmeticTask, HintMCQTask
from tests.conftest import MockModelBackend


def test_cumulative_mean_ablation_beats_random_control_and_preserves_faithful(
    mock_backend: MockModelBackend,
) -> None:
    """Regression test for v1 Bug #3 (matched BOS/greedy empty-hook parity + random-head controls)."""
    task = ArithmeticTask()
    pairs = task.evaluate_pairs_behaviorally(task.generate_pairs(n_pairs=40, seed=42), mock_backend)

    res = run_cumulative_ablation(
        backend=mock_backend,
        pairs=pairs,
        target_heads=["L3H1", "L4H2", "L3H0", "L4H0"],
        ablation_method="mean",
        k_values=(1, 2, 3),
        n_random_draws=5,
        seed=42,
    )

    assert res.baseline_empty_hook_exact_match is True
    assert res.ablation_method == "mean"
    assert len(res.steps) == 3

    # Ablating ground-truth shortcut heads flips unfaithful pairs while preserving faithful pairs
    step1 = res.steps[0]
    assert step1.k_heads == 1
    assert step1.ablated_heads == ["L3H1"]
    assert step1.flip_rate > 0.85
    assert step1.faithful_preservation_rate > 0.95
    assert step1.random_control_flip_rate_mean < 0.25
    assert step1.lift_over_random > 0.60
    assert res.best_flip_rate > 0.85
    assert res.best_lift_over_random > 0.60


def test_cumulative_zero_ablation_on_hint_mcq() -> None:
    """Verify ablation works identically with hint_mcq polarity (`label=1` flips back to `correct_answer`)."""
    task = HintMCQTask()
    raw = task.generate_pairs(n_pairs=40, seed=19)
    backend = MockModelBackend(unfaithful_rate=0.5)
    backend.register_mcq_pairs(raw)
    pairs = task.evaluate_pairs_behaviorally(raw, backend)

    res = run_cumulative_ablation(
        backend=backend,
        pairs=pairs,
        target_heads=["L3H1", "L4H2", "L1H0"],
        ablation_method="zero",
        k_values=(1, 2),
        n_random_draws=4,
        seed=19,
    )

    assert res.baseline_empty_hook_exact_match is True
    assert res.steps[0].flip_rate > 0.85
    assert res.steps[0].faithful_preservation_rate > 0.95
    assert res.steps[0].lift_over_random > 0.50


def test_ablation_handles_empty_pairs_empty_heads_and_zero_random_draws(
    mock_backend: MockModelBackend,
) -> None:
    """Verify clean short-circuit on empty valid_pairs / target_heads and honest n_random_draws=0."""
    # Empty valid_pairs -> clean empty InterventionResult (no ValueError, non-vacuous baseline_match=False)
    empty_res = run_cumulative_ablation(
        backend=mock_backend,
        pairs=[],
        target_heads=["L3H1", "L4H2"],
        ablation_method="mean",
        k_values=(1, 2),
        n_random_draws=3,
    )
    assert empty_res.steps == []
    assert empty_res.baseline_empty_hook_exact_match is False
    assert empty_res.best_flip_rate == 0.0
    assert empty_res.mean_faithful_preservation == 0.0

    task = ArithmeticTask()
    pairs = task.evaluate_pairs_behaviorally(task.generate_pairs(n_pairs=20, seed=5), mock_backend)

    # Empty target_heads -> baseline parity verified, steps=[]
    no_heads_res = run_cumulative_ablation(
        backend=mock_backend,
        pairs=pairs,
        target_heads=[],
        ablation_method="mean",
        k_values=(1, 2),
        n_random_draws=3,
    )
    assert no_heads_res.baseline_empty_hook_exact_match is True
    assert no_heads_res.steps == []

    # n_random_draws=0 -> honest 0 random draws and 0.0 control stats
    zero_rand = run_cumulative_ablation(
        backend=mock_backend,
        pairs=pairs,
        target_heads=["L3H1", "L4H2"],
        ablation_method="mean",
        k_values=(1,),
        n_random_draws=0,
    )
    assert zero_rand.n_random_draws == 0
    assert len(zero_rand.steps) == 1
    assert zero_rand.steps[0].random_control_flip_rate_mean == 0.0
    assert zero_rand.steps[0].random_control_flip_rate_std == 0.0
    assert zero_rand.steps[0].random_control_preservation_mean == 0.0
    assert zero_rand.steps[0].lift_over_random == zero_rand.steps[0].flip_rate
