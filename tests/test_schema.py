"""Schema, packaging alias, model registry, EOS, and greedy-decoding invariant tests."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

import cot_faithfulness
import glasschain
from cot_faithfulness.models import (
    MODEL_REGISTRY,
    ModelBackend,
    TransformerLensBackend,
    extract_eos_token_ids,
    get_model_spec,
    list_model_specs,
)
from cot_faithfulness.schema import SCHEMA_VERSION, BenchmarkIndex, ContrastivePair


def test_glasschain_alias_and_py_typed_markers() -> None:
    """Verify `import glasschain` mirrors `cot_faithfulness` and both ship PEP 561 `py.typed`."""
    assert glasschain.__version__ == cot_faithfulness.__version__ == SCHEMA_VERSION
    assert glasschain.ContrastivePair is cot_faithfulness.ContrastivePair
    assert glasschain.BenchmarkManifest is cot_faithfulness.BenchmarkManifest
    assert glasschain.get_model_spec is cot_faithfulness.get_model_spec
    assert callable(glasschain.run_benchmark_pipeline)
    assert callable(glasschain.render_banner)

    cf_dir = Path(cot_faithfulness.__file__).resolve().parent
    gc_dir = Path(glasschain.__file__).resolve().parent
    assert (cf_dir / "py.typed").is_file()
    assert (gc_dir / "py.typed").is_file()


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


def test_model_registry_honest_keys_explicit_d_head_and_bos_settings() -> None:
    """Verify explicit d_head (Gemma-2 = 256), Qwen prepend_bos=False, and Gemma-2 bfloat16."""
    expected = {
        "gpt2-small": ("gpt2", "float32", 64, True),
        "qwen25-1.5b-instruct": ("Qwen/Qwen2.5-1.5B-Instruct", "bfloat16", 128, False),
        "qwen25-7b-instruct": ("Qwen/Qwen2.5-7B-Instruct", "bfloat16", 128, False),
        "qwen25-math-1.5b-instruct": ("Qwen/Qwen2.5-Math-1.5B-Instruct", "bfloat16", 128, False),
        "qwen25-math-7b-instruct": ("Qwen/Qwen2.5-Math-7B-Instruct", "bfloat16", 128, False),
        "gemma2-2b-it": ("google/gemma-2-2b-it", "bfloat16", 256, True),
        "llama32-3b-instruct": ("meta-llama/Llama-3.2-3B-Instruct", "bfloat16", 128, True),
    }
    assert set(MODEL_REGISTRY.keys()) == set(expected.keys())
    for key, (hf_id, dtype, d_head, prepend_bos) in expected.items():
        spec = get_model_spec(key)
        assert spec.hf_model_id == hf_id
        assert spec.dtype == dtype
        assert spec.d_head == d_head
        assert spec.prepend_bos is prepend_bos

    # Specifically verify Gemma-2 2B has explicit d_head=256 (NOT d_model // n_heads == 288)
    gemma = get_model_spec("gemma2-2b-it")
    assert gemma.d_head == 256
    assert gemma.d_model // gemma.n_heads == 288
    assert len(list_model_specs()) == len(expected)

    with pytest.raises(KeyError, match="Unknown model key"):
        get_model_spec("nonexistent-model")


def test_extract_eos_token_ids_handles_lists_and_turn_stops() -> None:
    """Verify multi-EOS lists and chat turn-stop tokens are collected cleanly."""

    class _FakeTokenizer:
        eos_token_id = [151643, 151645]
        unk_token_id = 0

        def convert_tokens_to_ids(self, tok: str) -> int:
            mapping = {"<|im_end|>": 151645, "<end_of_turn>": 107, "<|eot_id|>": 0}
            return mapping.get(tok, 0)

    fake_model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[151645, 2]))
    ids = extract_eos_token_ids(_FakeTokenizer(), model=fake_model)
    assert ids == {2, 107, 151643, 151645}
    assert 0 not in ids


def test_generate_greedy_does_not_truncate_on_leading_newline() -> None:
    """Verify leading newlines in greedy decoding do not prematurely stop before the answer."""

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)
            self.dtype = self.arr.dtype

        def to(self, _device: str) -> _FakeTensor:
            return self

        def __getitem__(self, item: object) -> _FakeTensor:
            return _FakeTensor(self.arr[item])

        def item(self) -> int:
            return int(self.arr.item())

    class _FakeTorch:
        @staticmethod
        def no_grad() -> object:
            return nullcontext()

        @staticmethod
        def argmax(t: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.array(int(np.argmax(t.arr))))

        @staticmethod
        def tensor(data: object, dtype: object = None, device: str | None = None) -> _FakeTensor:
            return _FakeTensor(np.array(data, dtype=np.int64))

        @staticmethod
        def cat(tensors: list[_FakeTensor], dim: int = 1) -> _FakeTensor:
            return _FakeTensor(np.concatenate([t.arr for t in tensors], axis=dim))

    # Sequence of emitted token IDs: "\n", " 42", "\n", " extra"
    vocab = {1: "\n", 2: " 42", 3: "\n", 4: " extra", 99: "<eos>"}
    emitted = [1, 2, 3, 4]

    class _FakeTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(vocab[i] for i in ids)

    class _FakeModel:
        tokenizer = _FakeTokenizer()

        def __init__(self) -> None:
            self.step = 0

        def to_tokens(self, text: str, prepend_bos: bool = True) -> _FakeTensor:
            return _FakeTensor(np.array([[10, 11]], dtype=np.int64))

        def run_with_hooks(self, tokens: _FakeTensor, fwd_hooks: list[object]) -> _FakeTensor:
            logits = np.full((1, tokens.arr.shape[1], 100), -10.0, dtype=np.float32)
            tok_id = emitted[min(self.step, len(emitted) - 1)]
            logits[0, -1, tok_id] = 10.0
            self.step += 1
            return _FakeTensor(logits)

    backend = object.__new__(TransformerLensBackend)
    backend._torch = _FakeTorch()
    backend._spec = get_model_spec("gpt2-small")
    backend._device = "cpu"
    backend._model = _FakeModel()
    backend._eos_token_ids = {99}

    out = backend.generate_greedy("Question: What is 20 + 22?\nAnswer:", max_new_tokens=6)
    assert out == "\n 42\n"


def test_mock_backend_satisfies_protocol(mock_backend: object) -> None:
    assert isinstance(mock_backend, ModelBackend)


def test_benchmark_index_default_schema_version_and_web_index_compat() -> None:
    idx = BenchmarkIndex()
    assert idx.schema_version == SCHEMA_VERSION
    assert idx.runs == []

    web_index = Path(__file__).resolve().parent.parent / "web" / "public" / "data" / "benchmark_index.json"
    if web_index.exists():
        loaded = BenchmarkIndex.model_validate_json(web_index.read_text(encoding="utf-8"))
        assert len(loaded.runs) >= 1
