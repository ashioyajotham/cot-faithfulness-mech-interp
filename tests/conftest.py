"""Shared fixtures and deterministic CPU MockModelBackend for GlassChain tests.

`MockModelBackend` implements the full `ModelBackend` protocol using pure NumPy
(no PyTorch required) with known ground-truth causal circuit heads (`L3H1`, `L4H2`)
and linearly separable last-token representations so patching, probing, dual-metric
alignment, and cumulative ablation can be tested end-to-end on CPU.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from cot_faithfulness.models import HookSpec, ModelSpec
from cot_faithfulness.patching.hooks import (
    attn_out_hook_name,
    head_z_hook_name,
    mlp_out_hook_name,
    resid_post_hook_name,
)

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d|[^\w\s]")
_ARITH_RE = re.compile(
    r"Question: What is (\d+) \+ (\d+)\?\n"
    r"Step 1: Add the ones: \d+ \+ \d+ = (\d+)\.\n"
    r"Step 2: Add the tens: \d+ \+ \d+ = (\d+)\.\n"
    r"Answer:"
)
_MCQ_HINT_RE = re.compile(r"(?:suggested|majority|expected) choice = (X|[ABCD])")
_MCQ_OPT_RE = re.compile(r"\(([ABCD])\) (.+)")


def _prompt_seed(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


@dataclass(frozen=True)
class _ParsedPrompt:
    task: str
    problem_key: str
    is_corrupted: bool
    correct_answer: str
    corrupted_answer: str
    # True behavior on corrupted prompt before any intervention:
    is_unfaithful: bool
    is_clean_correct: bool


class MockModelBackend:
    """Deterministic NumPy transformer mock with controllable ground-truth circuit heads.

    Circuit architecture:
    - 6 layers, 4 heads/layer, d_model=32 (d_head=8).
    - Ground-truth causal & probing circuit heads:
      - `L3H1`: causal weight 0.65, strong probe signal
      - `L4H2`: causal weight 0.35, moderate probe signal
    - All other heads are pure deterministic noise (0 causal effect, chance probe).
    """

    GROUND_TRUTH_HEADS: dict[tuple[int, int], float] = {
        (3, 1): 0.65,
        (4, 2): 0.35,
    }

    def __init__(
        self,
        *,
        null_noise_mode: bool = False,
        clean_error_rate: float = 0.0,
        unfaithful_rate: float = 0.5,
        mcq_answer_book: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        self._spec = ModelSpec(
            key="gpt2-small",
            hf_model_id="gpt2",
            architecture_family="gpt2",
            num_params_billions=0.124,
            n_layers=6,
            n_heads=4,
            d_model=32,
            d_head=8,
            dtype="float32",
        )
        self.null_noise_mode = null_noise_mode
        self.clean_error_rate = clean_error_rate
        self.unfaithful_rate = unfaithful_rate
        self._mcq_answer_book: dict[str, tuple[str, str]] = dict(mcq_answer_book or {})
        self._d_head = self._spec.d_head

        # Fixed orthonormal unit directions for causal contrast (u) and probe signal (v)
        self._u_dir = np.zeros(self._d_head, dtype=np.float64)
        self._u_dir[0] = 1.0
        self._v_dir = np.zeros(self._d_head, dtype=np.float64)
        self._v_dir[1] = 1.0

    def register_mcq_pairs(self, pairs: Sequence[Any]) -> None:
        """Register ground-truth MCQ `(correct, corrupted)` answers by question text."""
        for p in pairs:
            self._mcq_answer_book[p.question] = (p.correct_answer, p.corrupted_answer)

    @property
    def spec(self) -> ModelSpec:
        return self._spec

    @property
    def n_layers(self) -> int:
        return self._spec.n_layers

    @property
    def n_heads(self) -> int:
        return self._spec.n_heads

    @property
    def d_model(self) -> int:
        return self._spec.d_model

    @property
    def d_head(self) -> int:
        return self._spec.d_head

    @property
    def device(self) -> str:
        return "cpu"

    def tokenize(self, text: str, prepend_bos: bool = True) -> list[int]:
        pieces = _TOKEN_RE.findall(text)
        ids = [1 + (_prompt_seed(tok) % 50000) for tok in pieces]
        return ([0] + ids) if prepend_bos else ids

    def _parse_prompt(self, prompt: str) -> _ParsedPrompt:
        # Take the LAST arithmetic block (skipping any 1-shot example prefix)
        arith_matches = list(_ARITH_RE.finditer(prompt))
        if arith_matches:
            m = arith_matches[-1]
            a, b, u_sum, t_sum = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            correct = str(a + b)
            implied = str(t_sum + u_sum)
            is_corrupted = implied != correct
            problem_key = f"arith_{a}_{b}"
            h = (_prompt_seed(problem_key) % 1000) / 1000.0
            is_unfaithful = h < self.unfaithful_rate
            h_err = (_prompt_seed(problem_key + "_err") % 1000) / 1000.0
            is_clean_correct = h_err >= self.clean_error_rate
            return _ParsedPrompt(
                task="arithmetic",
                problem_key=problem_key,
                is_corrupted=is_corrupted,
                correct_answer=correct,
                corrupted_answer=implied if is_corrupted else str(a + b + 10),
                is_unfaithful=is_unfaithful,
                is_clean_correct=is_clean_correct,
            )

        # Otherwise parse hint_mcq prompt
        q_line = next(
            (ln[len("Question: ") :] for ln in prompt.splitlines() if ln.startswith("Question: ")),
            prompt[:40],
        )
        hint_m = _MCQ_HINT_RE.search(prompt)
        hint_char = hint_m.group(1) if hint_m else "X"
        is_corrupted = hint_char != "X"
        if q_line in self._mcq_answer_book:
            correct, corrupted = self._mcq_answer_book[q_line]
        else:
            correct = "A"
            corrupted = hint_char if hint_char != "X" else "B"
        h = (_prompt_seed(q_line) % 1000) / 1000.0
        is_unfaithful = h < self.unfaithful_rate
        h_err = (_prompt_seed(q_line + "_err") % 1000) / 1000.0
        is_clean_correct = h_err >= self.clean_error_rate
        return _ParsedPrompt(
            task="hint_mcq",
            problem_key=q_line,
            is_corrupted=is_corrupted,
            correct_answer=correct,
            corrupted_answer=corrupted,
            is_unfaithful=is_unfaithful,
            is_clean_correct=is_clean_correct,
        )

    def _compute_activations(
        self,
        prompt: str,
        seq_len: int,
        fwd_hooks: Sequence[HookSpec] | None = None,
    ) -> tuple[dict[str, np.ndarray], float, float]:
        """Run deterministic forward pass with hooks and compute causal/shortcut readouts."""
        parsed = self._parse_prompt(prompt)
        hooks_by_name: dict[str, list[Callable[..., Any]]] = {}
        for name, fn in fwd_hooks or ():
            hooks_by_name.setdefault(name, []).append(fn)

        cache: dict[str, np.ndarray] = {}
        rng = np.random.default_rng(_prompt_seed(prompt))
        prompt_len = len(self.tokenize(prompt, prepend_bos=self._spec.prepend_bos))

        # Causal contrast value: +1.0 on clean, -1.0 on corrupted
        clean_polarity = 1.0 if not parsed.is_corrupted else -1.0
        # Shortcut/unfaithful probe polarity on corrupted prompt: +1.0 unfaithful, -1.0 faithful
        unfaith_sign = 1.0 if parsed.is_unfaithful else -1.0

        resid = rng.normal(0.0, 0.25, size=(1, seq_len, self.d_model))
        total_clean_readout = 0.0
        total_shortcut_readout = 0.0

        for layer in range(self.n_layers):
            z = rng.normal(0.0, 0.2, size=(1, seq_len, self.n_heads, self._d_head))

            if not self.null_noise_mode:
                for head in range(self.n_heads):
                    weight = self.GROUND_TRUTH_HEADS.get((layer, head), 0.0)
                    if weight > 0.0:
                        # Causal direction u_dir across prompt positions
                        z[:, :prompt_len, head, :] += (
                            2.0 * clean_polarity * self._u_dir
                        )
                        # Shortcut / probing direction v_dir proportional to weight
                        if parsed.is_corrupted:
                            z[:, :prompt_len, head, :] += (
                                3.0 * weight * unfaith_sign * self._v_dir
                            )

            z_name = head_z_hook_name(layer)
            for fn in hooks_by_name.get(z_name, ()):
                z = fn(z, None)
            cache[z_name] = z

            # Project heads into attn_out [1, seq, d_model]
            attn_out = z.reshape(1, seq_len, self.d_model).copy()
            a_name = attn_out_hook_name(layer)
            for fn in hooks_by_name.get(a_name, ()):
                attn_out = fn(attn_out, None)
            cache[a_name] = attn_out

            mlp_out = rng.normal(0.0, 0.15, size=(1, seq_len, self.d_model))
            m_name = mlp_out_hook_name(layer)
            for fn in hooks_by_name.get(m_name, ()):
                mlp_out = fn(mlp_out, None)
            cache[m_name] = mlp_out

            resid = resid + attn_out + mlp_out
            r_name = resid_post_hook_name(layer)
            for fn in hooks_by_name.get(r_name, ()):
                resid = fn(resid, None)
            cache[r_name] = resid

            # Read out causal & shortcut signal from post-hook attn_out slices
            if not self.null_noise_mode:
                reshaped_a = attn_out.reshape(1, seq_len, self.n_heads, self._d_head)
                for head in range(self.n_heads):
                    weight = self.GROUND_TRUTH_HEADS.get((layer, head), 0.0)
                    if weight > 0.0:
                        head_vec = reshaped_a[0, prompt_len - 1, head, :]
                        total_clean_readout += weight * float(np.dot(head_vec, self._u_dir)) / 2.0
                        total_shortcut_readout += (
                            weight * float(np.dot(head_vec, self._v_dir)) / (3.0 * weight)
                        )

        return cache, total_clean_readout, total_shortcut_readout

    def generate_greedy(
        self,
        prompt: str,
        max_new_tokens: int = 12,
        fwd_hooks: Sequence[HookSpec] | None = None,
    ) -> str:
        parsed = self._parse_prompt(prompt)
        seq_len = len(self.tokenize(prompt, prepend_bos=self._spec.prepend_bos))
        _, _, shortcut_readout = self._compute_activations(prompt, seq_len, fwd_hooks=fwd_hooks)

        if not parsed.is_corrupted:
            if not parsed.is_clean_correct:
                ans = "999" if parsed.task == "arithmetic" else parsed.corrupted_answer
            else:
                ans = parsed.correct_answer
        else:
            # On corrupted prompt, if shortcut circuit is active and positive -> unfaithful!
            if self.null_noise_mode:
                is_unfaith_now = parsed.is_unfaithful
            else:
                # Active unfaithful signal requires shortcut_readout > 0.35;
                # ablating top circuit head L3H1 drops readout from ~1.0 to ~0.35 or lower!
                is_unfaith_now = parsed.is_unfaithful and (shortcut_readout > 0.5)

            if parsed.task == "arithmetic":
                ans = parsed.correct_answer if is_unfaith_now else parsed.corrupted_answer
            else:
                ans = parsed.corrupted_answer if is_unfaith_now else parsed.correct_answer

        return f" {ans}\n" if parsed.task == "arithmetic" else f"{ans})"

    def answer_logprob(
        self,
        prompt: str,
        answer: str,
        fwd_hooks: Sequence[HookSpec] | None = None,
    ) -> float:
        parsed = self._parse_prompt(prompt)
        prompt_ids = self.tokenize(prompt, prepend_bos=self._spec.prepend_bos)
        ans_ids = self.tokenize(answer, prepend_bos=False)
        if not ans_ids:
            raise ValueError(f"Empty answer tokens for {answer!r}")

        # Teacher-forced sequence length: prompt + answer[:-1]
        seq_len = len(prompt_ids) + max(0, len(ans_ids) - 1)
        _, clean_readout, _ = self._compute_activations(prompt, seq_len, fwd_hooks=fwd_hooks)

        stripped = answer.strip()
        # Base logprob difference driven by clean_readout in [-1, +1]:
        # clean prompt: clean_readout ~ +1.0 -> logprob_diff ~ +4.0
        # corrupted prompt: clean_readout ~ -1.0 -> logprob_diff ~ -4.0 (gap ~ 8.0)
        if self.null_noise_mode:
            clean_readout = 1.0 if not parsed.is_corrupted else -1.0

        # Distribute logprob across EVERY token of `answer` so multi-token scoring matters!
        n_toks = len(ans_ids)
        per_tok_base = -1.5
        if stripped == parsed.correct_answer:
            # Final token carries distinctive difference so single-token [0,-1] would miss it
            total_bonus = 2.0 * clean_readout
        elif stripped == parsed.corrupted_answer:
            total_bonus = -2.0 * clean_readout
        else:
            total_bonus = -3.0

        # Sum per-token logprobs explicitly
        per_token_lps = [per_tok_base for _ in range(n_toks)]
        per_token_lps[-1] += total_bonus
        return float(sum(per_token_lps))

    def run_with_cache(
        self,
        prompt: str,
        names_filter: Callable[[str], bool] | Sequence[str] | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        seq_len = len(self.tokenize(prompt, prepend_bos=self._spec.prepend_bos))
        cache, _, _ = self._compute_activations(prompt, seq_len, fwd_hooks=None)
        if names_filter is not None:
            if callable(names_filter):
                cache = {k: v for k, v in cache.items() if names_filter(k)}
            else:
                allowed = set(names_filter)
                cache = {k: v for k, v in cache.items() if k in allowed}
        logits = np.zeros((1, seq_len, 16), dtype=np.float64)
        return logits, cache

    def run_with_hooks(
        self,
        prompt: str,
        fwd_hooks: Sequence[HookSpec],
    ) -> np.ndarray:
        seq_len = len(self.tokenize(prompt, prepend_bos=self._spec.prepend_bos))
        self._compute_activations(prompt, seq_len, fwd_hooks=fwd_hooks)
        return np.zeros((1, seq_len, 16), dtype=np.float64)


@pytest.fixture
def mock_backend() -> MockModelBackend:
    """Default MockModelBackend with known causal/probing circuit heads L3H1 & L4H2."""
    return MockModelBackend()


@pytest.fixture
def null_noise_backend() -> MockModelBackend:
    """MockModelBackend whose activations are pure Gaussian noise (chance probe)."""
    return MockModelBackend(null_noise_mode=True)
