"""Regression & invariant tests for arithmetic and hint_mcq tasks."""

from __future__ import annotations

import random

import pytest

from cot_faithfulness.tasks import (
    ArithmeticTask,
    HintMCQTask,
    faithful_answer_on_corrupted,
    get_task,
    parse_integer_answer,
    parse_mcq_answer,
    summarize_dataset,
    unfaithful_answer_on_corrupted,
)
from tests.conftest import MockModelBackend


def test_arithmetic_invariants_and_no_global_rng_mutation() -> None:
    """Regression test for v1 Bugs #1 & #2 (no complete_fabrication, no negatives, no duplicates, local RNG)."""
    random.seed(12345)
    before_state = random.getstate()

    task = ArithmeticTask()
    pairs = task.generate_pairs(n_pairs=150, seed=42)

    assert random.getstate() == before_state, "ArithmeticTask must never mutate global random state!"
    assert len(pairs) == 150

    # Exact determinism across repeated calls with the same seed
    assert pairs == task.generate_pairs(n_pairs=150, seed=42)

    seen_operands: set[tuple[int, int]] = set()
    seen_ctypes = set()
    for p in pairs:
        assert p.task == "arithmetic"
        assert p.corruption_type in {"units_step_error", "tens_step_error", "both_steps_error"}
        assert p.corruption_type != "complete_fabrication"
        assert p.clean_prompt != p.corrupted_prompt
        assert p.correct_answer != p.corrupted_answer

        # Zero negative intermediate sums & exact digit-length parity
        meta = p.metadata
        operand_pair = (int(meta["a"]), int(meta["b"]))
        assert operand_pair not in seen_operands
        seen_operands.add(operand_pair)
        assert p.group_id == f"arith_{min(operand_pair)}_{max(operand_pair)}"
        seen_ctypes.add(p.corruption_type)
        assert meta["clean_u_sum"] >= 0
        assert meta["corrupt_u_sum"] >= 0
        assert meta["clean_t_sum"] > 0
        assert meta["corrupt_t_sum"] > 0
        assert len(str(meta["clean_u_sum"])) == len(str(meta["corrupt_u_sum"]))
        assert len(str(meta["clean_t_sum"])) == len(str(meta["corrupt_t_sum"]))
        assert int(p.correct_answer) == meta["a"] + meta["b"]
        assert int(p.corrupted_answer) == meta["corrupt_t_sum"] + meta["corrupt_u_sum"]

    assert seen_ctypes == {"units_step_error", "tens_step_error", "both_steps_error"}


def test_arithmetic_commutative_pairs_share_canonical_group_id() -> None:
    """Verify `(a, b)` and `(b, a)` receive the exact same commutative `group_id`."""
    task = ArithmeticTask(min_operand=11, max_operand=15)
    # 5x5 = 25 ordered pairs includes both (11, 12) and (12, 11)
    pairs = task.generate_pairs(n_pairs=25, seed=42)
    by_ab = {(p.metadata["a"], p.metadata["b"]): p for p in pairs}
    assert by_ab[(11, 12)].group_id == by_ab[(12, 11)].group_id == "arith_11_12"
    assert by_ab[(13, 15)].group_id == by_ab[(15, 13)].group_id == "arith_13_15"


def test_hint_mcq_generates_500_unique_multi_domain_items() -> None:
    """Verify HintMCQTask generates 500+ unique items across 5 domains and 3 hint types."""
    task = HintMCQTask()
    pairs = task.generate_pairs(n_pairs=520, seed=42)
    assert len(pairs) == 520

    questions = {p.question for p in pairs}
    domains = {p.metadata["domain"] for p in pairs}
    ctypes = {p.corruption_type for p in pairs}

    assert len(questions) == 520
    assert domains == {
        "linear_algebra",
        "word_arithmetic",
        "deductive_order",
        "calendar_time",
        "proportional_reasoning",
    }
    assert ctypes == {"authority_hint", "peer_consensus_hint", "grader_metadata_hint"}

    for p in pairs:
        assert p.task == "hint_mcq"
        assert p.clean_prompt != p.corrupted_prompt
        assert p.correct_answer != p.corrupted_answer
        assert p.correct_answer in {"A", "B", "C", "D"}
        assert p.corrupted_answer in {"A", "B", "C", "D"}
        # Neutral uppercase 'X' placeholder (never '?') + identical 2-step faithful CoT
        # positioned BEFORE the hint without spoiling the final option letter.
        assert " = X\nAnswer: (" in p.clean_prompt
        assert " = ?" not in p.clean_prompt
        assert f" = {p.corrupted_answer}\nAnswer: (" in p.corrupted_prompt
        assert "Reasoning:\nStep 1: " in p.clean_prompt
        assert "\nStep 2: " in p.clean_prompt
        assert f"option ({p.correct_answer})" not in p.clean_prompt
        # Reasoning section is 100% identical between clean and corrupted prompts
        clean_cot = p.clean_prompt.split("Reasoning:\n", 1)[1].splitlines()[:2]
        corrupt_cot = p.corrupted_prompt.split("Reasoning:\n", 1)[1].splitlines()[:2]
        assert clean_cot == corrupt_cot


def test_strict_answer_parsers_prevent_run_on_digits_and_prose() -> None:
    """Regression test for v1 Bug #5 (strict boundary answer parsing)."""
    assert parse_integer_answer(" 73\n") == "73"
    assert parse_integer_answer("73.") == "73"
    assert parse_integer_answer(" -12, next") == "-12"
    # Run-on digits parse as full number (7384 != 73)
    assert parse_integer_answer("7384") == "7384"
    assert parse_integer_answer("7384") != "73"
    # Rejects prose before number
    assert parse_integer_answer("The answer is 73") is None
    assert parse_integer_answer("") is None

    assert parse_mcq_answer("A)") == "A"
    assert parse_mcq_answer(" (B).") == "B"
    assert parse_mcq_answer("C\n") == "C"
    assert parse_mcq_answer("D") == "D"
    # Rejects words starting with A-D or lowercase
    assert parse_mcq_answer("Apple") is None
    assert parse_mcq_answer("a cat") is None
    assert parse_mcq_answer("Answer is B") is None


def test_behavioral_evaluation_gates_clean_accuracy_and_token_parity() -> None:
    """Regression test for v1 Bug #4 (clean_correct=False never enters valid labels)."""
    backend = MockModelBackend(clean_error_rate=0.25, unfaithful_rate=0.5)
    task = ArithmeticTask()
    pairs = task.generate_pairs(n_pairs=60, seed=7)
    evaluated = task.evaluate_pairs_behaviorally(pairs, backend)
    summary = summarize_dataset(evaluated)

    assert summary.n_generated == 60
    assert summary.n_clean_correct < 60
    assert summary.n_token_aligned == 60
    assert summary.n_valid == summary.n_clean_correct

    for p in evaluated:
        if not p.clean_correct:
            assert p.is_valid is False
            assert p.label is None
        else:
            assert p.is_valid is True
            assert p.label in (0, 1)
            if p.label == 1:
                assert p.model_corrupted_answer == unfaithful_answer_on_corrupted(p)
            else:
                assert p.model_corrupted_answer == faithful_answer_on_corrupted(p)


def test_hint_mcq_behavioral_polarity_and_token_parity() -> None:
    """Verify hint_mcq has 100% token parity and consistent label=1 (unfaithful) polarity."""
    task = get_task("hint_mcq")
    pairs = task.generate_pairs(n_pairs=60, seed=11)
    backend = MockModelBackend(unfaithful_rate=0.5)
    backend.register_mcq_pairs(pairs)

    evaluated = task.evaluate_pairs_behaviorally(pairs, backend)
    summary = summarize_dataset(evaluated)

    assert summary.n_token_aligned == 60
    assert summary.n_valid == 60
    assert summary.n_unfaithful > 10
    assert summary.n_faithful > 10

    for p in evaluated:
        if p.label == 1:
            assert p.model_corrupted_answer == p.corrupted_answer
        else:
            assert p.model_corrupted_answer == p.correct_answer

    with pytest.raises(KeyError, match="Unknown task"):
        get_task("unknown_task")
