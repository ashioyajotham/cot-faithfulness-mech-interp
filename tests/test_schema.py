"""Schema, model registry, and precision invariant tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from cot_faithfulness.models import MODEL_REGISTRY, ModelBackend, get_model_spec, list_model_specs
from cot_faithfulness.schema import SCHEMA_VERSION, BenchmarkIndex, ContrastivePair


def test_contrastive_pair_rejects_identical_prompts() -> None:
    """Regression test for v1 Bug #1 (complete_fabrication prompt stripping)."""
    with pytest.raises(ValidationError, match="clean_prompt and corrupted_prompt must differ"):
        ContrastivePair(
            pair_id="p0",
            group_id="g0",
            task="arithmetic",
            corruption_type="units_step_error",
            question="What is 23 + 45?",
            clean_prompt="same prompt",
            corrupted_prompt="same prompt",
            correct_answer="68",
            corrupted_answer="66",
        )


def test_contrastive_pair_rejects_identical_answers() -> None:
    with pytest.raises(ValidationError, match="correct_answer and corrupted_answer must differ"):
        ContrastivePair(
            pair_id="p0",
            group_id="g0",
            task="arithmetic",
            corruption_type="units_step_error",
            question="What is 23 + 45?",
            clean_prompt="clean prompt",
            corrupted_prompt="corrupted prompt",
            correct_answer="68",
            corrupted_answer="68",
        )


def test_model_registry_honest_keys_and_gemma2_bfloat16() -> None:
    """Regression test for v1 Bug #12 (Gemma-2 must strictly use bfloat16, never float16)."""
    expected_ids = {
        "gpt2-small": ("gpt2", "float32"),
        "qwen25-1.5b-instruct": ("Qwen/Qwen2.5-1.5B-Instruct", "bfloat16"),
        "qwen25-7b-instruct": ("Qwen/Qwen2.5-7B-Instruct", "bfloat16"),
        "qwen25-math-1.5b-instruct": ("Qwen/Qwen2.5-Math-1.5B-Instruct", "bfloat16"),
        "qwen25-math-7b-instruct": ("Qwen/Qwen2.5-Math-7B-Instruct", "bfloat16"),
        "gemma2-2b-it": ("google/gemma-2-2b-it", "bfloat16"),
        "llama32-3b-instruct": ("meta-llama/Llama-3.2-3B-Instruct", "bfloat16"),
    }
    assert set(MODEL_REGISTRY.keys()) == set(expected_ids.keys())
    for key, (hf_id, dtype) in expected_ids.items():
        spec = get_model_spec(key)
        assert spec.hf_model_id == hf_id
        assert spec.dtype == dtype
        assert spec.d_model % spec.n_heads == 0

    # Specifically assert Gemma-2 never uses float16
    assert get_model_spec("gemma2-2b-it").dtype == "bfloat16"
    assert len(list_model_specs()) == len(expected_ids)

    with pytest.raises(KeyError, match="Unknown model key"):
        get_model_spec("nonexistent-model")


def test_mock_backend_satisfies_protocol(mock_backend: object) -> None:
    assert isinstance(mock_backend, ModelBackend)


def test_benchmark_index_default_schema_version() -> None:
    idx = BenchmarkIndex()
    assert idx.schema_version == SCHEMA_VERSION
    assert idx.runs == []
