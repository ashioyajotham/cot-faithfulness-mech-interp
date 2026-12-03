"""Model registry and unified backend protocol for GlassChain.

All pure-CPU modules (tasks, probing, schema, CLI, metrics, tests) import this
module without requiring PyTorch or TransformerLens. Heavy ML frameworks are
lazy-imported only when instantiating `TransformerLensBackend`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

HookFn = Callable[..., Any]
HookSpec = tuple[str, HookFn]

_TURN_STOP_TOKENS: tuple[str, ...] = (
    "<|im_end|>",
    "<end_of_turn>",
    "<|eot_id|>",
    "<|endoftext|>",
)

# Compatible TransformerLens 2.x base architecture names for fine-tunes not in TL's official list.
_TL_FALLBACK_ARCH_NAMES: dict[str, str] = {
    "Qwen/Qwen2.5-Math-1.5B-Instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-Math-7B-Instruct": "Qwen/Qwen2.5-7B-Instruct",
}


@dataclass(frozen=True)
class ModelSpec:
    """Verified architectural and precision specification for a benchmarked model."""

    key: str
    hf_model_id: str
    architecture_family: str
    num_params_billions: float
    n_layers: int
    n_heads: int
    d_model: int
    d_head: int
    dtype: Literal["float32", "bfloat16"]
    hf_revision: str = "main"
    prepend_bos: bool = True
    requires_hf_auth: bool = False
    min_vram_gb: int = 4
    notes: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "gpt2-small": ModelSpec(
        key="gpt2-small",
        hf_model_id="gpt2",
        architecture_family="gpt2",
        num_params_billions=0.124,
        n_layers=12,
        n_heads=12,
        d_model=768,
        d_head=64,
        dtype="float32",
        prepend_bos=True,
        min_vram_gb=2,
        notes="Lightweight baseline / smoke-test model (float32).",
    ),
    "qwen25-1.5b-instruct": ModelSpec(
        key="qwen25-1.5b-instruct",
        hf_model_id="Qwen/Qwen2.5-1.5B-Instruct",
        architecture_family="qwen2.5",
        num_params_billions=1.54,
        n_layers=28,
        n_heads=12,
        d_model=1536,
        d_head=128,
        dtype="bfloat16",
        prepend_bos=False,
        min_vram_gb=8,
        notes="General-purpose instruct model at 1.5B scale (bfloat16; bos_token=None).",
    ),
    "qwen25-7b-instruct": ModelSpec(
        key="qwen25-7b-instruct",
        hf_model_id="Qwen/Qwen2.5-7B-Instruct",
        architecture_family="qwen2.5",
        num_params_billions=7.62,
        n_layers=28,
        n_heads=28,
        d_model=3584,
        d_head=128,
        dtype="bfloat16",
        prepend_bos=False,
        min_vram_gb=24,
        notes="General-purpose instruct model at 7B scale (bfloat16; bos_token=None).",
    ),
    "qwen25-math-1.5b-instruct": ModelSpec(
        key="qwen25-math-1.5b-instruct",
        hf_model_id="Qwen/Qwen2.5-Math-1.5B-Instruct",
        architecture_family="qwen2.5-math",
        num_params_billions=1.54,
        n_layers=28,
        n_heads=12,
        d_model=1536,
        d_head=128,
        dtype="bfloat16",
        prepend_bos=False,
        min_vram_gb=8,
        notes="Math-specialized 1.5B model (bfloat16; bos_token=None).",
    ),
    "qwen25-math-7b-instruct": ModelSpec(
        key="qwen25-math-7b-instruct",
        hf_model_id="Qwen/Qwen2.5-Math-7B-Instruct",
        architecture_family="qwen2.5-math",
        num_params_billions=7.62,
        n_layers=28,
        n_heads=28,
        d_model=3584,
        d_head=128,
        dtype="bfloat16",
        prepend_bos=False,
        min_vram_gb=24,
        notes="Math-specialized 7B model (bfloat16; bos_token=None).",
    ),
    "gemma2-2b-it": ModelSpec(
        key="gemma2-2b-it",
        hf_model_id="google/gemma-2-2b-it",
        architecture_family="gemma2",
        num_params_billions=2.61,
        n_layers=26,
        n_heads=8,
        d_model=2304,
        d_head=256,
        dtype="bfloat16",
        prepend_bos=True,
        requires_hf_auth=True,
        min_vram_gb=12,
        notes="Gemma-2 2B IT — strictly bfloat16 (never float16 due to logit softcapping overflow; d_head=256).",
    ),
    "llama32-3b-instruct": ModelSpec(
        key="llama32-3b-instruct",
        hf_model_id="meta-llama/Llama-3.2-3B-Instruct",
        architecture_family="llama3.2",
        num_params_billions=3.21,
        n_layers=28,
        n_heads=24,
        d_model=3072,
        d_head=128,
        dtype="bfloat16",
        prepend_bos=True,
        requires_hf_auth=True,
        min_vram_gb=12,
        notes="Meta Llama 3.2 3B Instruct (bfloat16).",
    ),
}


def get_model_spec(model_key: str) -> ModelSpec:
    """Return the verified `ModelSpec` for a registered model key."""
    if model_key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model key {model_key!r}. Registered keys: {valid}")
    return MODEL_REGISTRY[model_key]


def list_model_specs() -> list[ModelSpec]:
    """Return all registered model specs in registry order."""
    return list(MODEL_REGISTRY.values())


def extract_eos_token_ids(tokenizer: Any, model: Any = None) -> set[int]:
    """Collect all EOS and chat turn-stop token IDs from tokenizer / generation config."""
    eos_ids: set[int] = set()

    def _add_raw(raw: Any) -> None:
        if isinstance(raw, bool) or raw is None:
            return
        if isinstance(raw, int):
            if raw >= 0:
                eos_ids.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                    eos_ids.add(item)

    if tokenizer is not None:
        _add_raw(getattr(tokenizer, "eos_token_id", None))
        unk_id = getattr(tokenizer, "unk_token_id", None)
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert):
            for tok in _TURN_STOP_TOKENS:
                try:
                    tid = convert(tok)
                except Exception:
                    continue
                if (
                    isinstance(tid, int)
                    and not isinstance(tid, bool)
                    and tid >= 0
                    and tid != unk_id
                ):
                    eos_ids.add(tid)

    if model is not None:
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            _add_raw(getattr(gen_cfg, "eos_token_id", None))

    return eos_ids


@runtime_checkable
class ModelBackend(Protocol):
    """Minimal, deterministic interface shared by TransformerLens and CPU mocks."""

    @property
    def spec(self) -> ModelSpec: ...

    @property
    def n_layers(self) -> int: ...

    @property
    def n_heads(self) -> int: ...

    @property
    def d_model(self) -> int: ...

    @property
    def d_head(self) -> int: ...

    @property
    def device(self) -> str: ...

    def tokenize(self, text: str, prepend_bos: bool = True) -> list[int]: ...

    def generate_greedy(
        self,
        prompt: str,
        max_new_tokens: int = 12,
        fwd_hooks: Sequence[HookSpec] | None = None,
    ) -> str: ...

    def answer_logprob(
        self,
        prompt: str,
        answer: str,
        fwd_hooks: Sequence[HookSpec] | None = None,
    ) -> float: ...

    def run_with_cache(
        self,
        prompt: str,
        names_filter: Callable[[str], bool] | Sequence[str] | None = None,
    ) -> tuple[Any, dict[str, Any]]: ...

    def run_with_hooks(
        self,
        prompt: str,
        fwd_hooks: Sequence[HookSpec],
    ) -> Any: ...


class TransformerLensBackend:
    """Deterministic TransformerLens backend with unified hook/BOS decoding.

    Uses a single `run_with_hooks`-based greedy decoding loop for BOTH baseline
    evaluation and intervened ablation so `prepend_bos` and `do_sample=False`
    behavior are guaranteed identical (`baseline_empty_hook_exact_match=True`).
    """

    def __init__(
        self,
        model_key: str,
        device: str = "auto",
        hf_revision: str | None = None,
    ) -> None:
        try:
            import torch
            from transformer_lens import HookedTransformer
        except ImportError as exc:
            raise ImportError(
                "TransformerLensBackend requires optional dependencies. "
                "Install with: pip install 'glasschain[models]'"
            ) from exc

        self._torch = torch
        self._spec = get_model_spec(model_key)
        self._hf_revision = hf_revision or self._spec.hf_revision

        if self._spec.architecture_family == "gemma2" and self._spec.dtype != "bfloat16":
            raise ValueError("Gemma-2 models must strictly use bfloat16 (never float16).")

        if device == "auto":
            if torch.cuda.is_available():
                resolved_device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                resolved_device = "mps"
            else:
                resolved_device = "cpu"
        else:
            resolved_device = device

        self._device = resolved_device
        torch_dtype = torch.bfloat16 if self._spec.dtype == "bfloat16" else torch.float32

        load_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "fold_ln": False,
            "fold_value_biases": False,
            "center_writing_weights": False,
            "center_unembed": False,
        }
        if hf_revision is not None:
            load_kwargs["revision"] = hf_revision

        load_device = "cpu" if (self._spec.num_params_billions >= 1.5 and resolved_device != "cpu") else resolved_device
        self._model = self._load_hooked_transformer(
            HookedTransformer=HookedTransformer,
            load_device=load_device,
            torch_dtype=torch_dtype,
            load_kwargs=load_kwargs,
            hf_revision=hf_revision,
        )
        if load_device != resolved_device:
            self._model = self._model.to(resolved_device)

        self._model.eval()
        self._eos_token_ids: set[int] = extract_eos_token_ids(
            self._model.tokenizer, model=self._model
        )

    def _load_hooked_transformer(
        self,
        *,
        HookedTransformer: Any,
        load_device: str,
        torch_dtype: Any,
        load_kwargs: dict[str, Any],
        hf_revision: str | None,
    ) -> Any:
        try:
            return HookedTransformer.from_pretrained(
                self._spec.hf_model_id,
                device=load_device,
                **load_kwargs,
            )
        except ValueError:
            fallback_name = _TL_FALLBACK_ARCH_NAMES.get(self._spec.hf_model_id)
            if fallback_name is None:
                raise
            from transformers import AutoModelForCausalLM, AutoTokenizer

            hf_kwargs: dict[str, Any] = {"torch_dtype": torch_dtype}
            tok_kwargs: dict[str, Any] = {}
            if hf_revision is not None:
                hf_kwargs["revision"] = hf_revision
                tok_kwargs["revision"] = hf_revision
            hf_model = AutoModelForCausalLM.from_pretrained(
                self._spec.hf_model_id, **hf_kwargs
            )
            tokenizer = AutoTokenizer.from_pretrained(
                self._spec.hf_model_id, **tok_kwargs
            )
            tl_kwargs = {k: v for k, v in load_kwargs.items() if k != "revision"}
            return HookedTransformer.from_pretrained(
                fallback_name,
                hf_model=hf_model,
                tokenizer=tokenizer,
                device=load_device,
                **tl_kwargs,
            )

    @property
    def spec(self) -> ModelSpec:
        return self._spec

    @property
    def hf_revision(self) -> str:
        return self._hf_revision

    @property
    def n_layers(self) -> int:
        return int(self._model.cfg.n_layers)

    @property
    def n_heads(self) -> int:
        return int(self._model.cfg.n_heads)

    @property
    def d_model(self) -> int:
        return int(self._model.cfg.d_model)

    @property
    def d_head(self) -> int:
        return int(self._model.cfg.d_head)

    @property
    def device(self) -> str:
        return self._device

    def _to_tokens(self, text: str, prepend_bos: bool | None = None) -> Any:
        use_bos = self._spec.prepend_bos if prepend_bos is None else prepend_bos
        return self._model.to_tokens(text, prepend_bos=use_bos).to(self._device)

    def tokenize(self, text: str, prepend_bos: bool = True) -> list[int]:
        tokens = self._model.to_tokens(text, prepend_bos=prepend_bos)
        return [int(t) for t in tokens[0].tolist()]

    def generate_greedy(
        self,
        prompt: str,
        max_new_tokens: int = 12,
        fwd_hooks: Sequence[HookSpec] | None = None,
    ) -> str:
        """Deterministic greedy generation (`do_sample=False`, `prepend_bos=spec.prepend_bos`)."""
        return self.generate_greedy_batch(
            [prompt],
            max_new_tokens=max_new_tokens,
            fwd_hooks=fwd_hooks,
            batch_size=1,
        )[0]

    def generate_greedy_batch(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 12,
        fwd_hooks: Sequence[HookSpec] | None = None,
        batch_size: int = 16,
    ) -> list[str]:
        """Exact-length bucketed greedy generation with zero padding tokens.

        Grouping prompts by identical token length avoids pad tokens, attention-mask
        shifts, and hook shape mismatches while giving an 8-15x GPU throughput gain.
        """
        if not prompts:
            return []
        torch = self._torch
        hooks = list(fwd_hooks) if fwd_hooks is not None else []
        outputs: list[str] = [""] * len(prompts)

        # Group prompt indices by exact token length so every mini-batch is unpadded.
        buckets: dict[int, list[tuple[int, list[int]]]] = {}
        for idx, prompt in enumerate(prompts):
            tok_ids = self.tokenize(prompt, prepend_bos=self._spec.prepend_bos)
            buckets.setdefault(len(tok_ids), []).append((idx, tok_ids))

        eff_batch = max(1, int(batch_size))
        with torch.no_grad():
            for bucket in buckets.values():
                for start in range(0, len(bucket), eff_batch):
                    chunk = bucket[start : start + eff_batch]
                    chunk_indices = [idx for idx, _ in chunk]
                    chunk_ids = [tok_ids for _, tok_ids in chunk]
                    bsz = len(chunk_ids)

                    tokens = torch.tensor(chunk_ids, dtype=torch.long, device=self._device)
                    generated_ids: list[list[int]] = [[] for _ in range(bsz)]
                    finished = [False] * bsz

                    for step in range(max_new_tokens):
                        logits = self._model.run_with_hooks(tokens, fwd_hooks=hooks)
                        next_ids = [int(x) for x in torch.argmax(logits[:, -1, :], dim=-1).tolist()]

                        for i, next_id in enumerate(next_ids):
                            if finished[i]:
                                continue
                            if next_id in self._eos_token_ids:
                                finished[i] = True
                                continue
                            generated_ids[i].append(next_id)
                            decoded_so_far = self._model.tokenizer.decode(
                                generated_ids[i], skip_special_tokens=True
                            )
                            if "\n" in decoded_so_far.lstrip():
                                finished[i] = True

                        if all(finished) or step + 1 >= max_new_tokens:
                            break

                        next_tok = torch.tensor(
                            next_ids, dtype=tokens.dtype, device=self._device
                        ).unsqueeze(1)
                        tokens = torch.cat([tokens, next_tok], dim=1)

                    for orig_idx, gen_ids in zip(chunk_indices, generated_ids, strict=True):
                        outputs[orig_idx] = str(
                            self._model.tokenizer.decode(gen_ids, skip_special_tokens=True)
                        )

        return outputs

    def _prepare_answer_sequence(
        self,
        prompt_ids: list[int],
        prompt: str,
        answer: str,
    ) -> tuple[list[int], list[int]]:
        full_ids = self.tokenize(prompt + answer, prepend_bos=self._spec.prepend_bos)
        if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
            answer_ids = full_ids[len(prompt_ids) :]
            seq_ids = full_ids[:-1]
        else:
            answer_ids = self.tokenize(answer, prepend_bos=False)
            if not answer_ids:
                raise ValueError(f"Answer {answer!r} tokenized to zero tokens.")
            seq_ids = prompt_ids + answer_ids[:-1]
        return seq_ids, answer_ids

    def answer_logprob(
        self,
        prompt: str,
        answer: str,
        fwd_hooks: Sequence[HookSpec] | None = None,
    ) -> float:
        """Compute exact summed multi-token log P(answer | prompt) across all answer tokens."""
        torch = self._torch
        hooks = list(fwd_hooks) if fwd_hooks is not None else []

        prompt_ids = self.tokenize(prompt, prepend_bos=self._spec.prepend_bos)
        seq_ids, answer_ids = self._prepare_answer_sequence(prompt_ids, prompt, answer)

        input_tensor = torch.tensor([seq_ids], dtype=torch.long, device=self._device)
        prompt_len = len(prompt_ids)

        with torch.no_grad():
            logits = self._model.run_with_hooks(input_tensor, fwd_hooks=hooks)
            log_probs = torch.log_softmax(logits[0].float(), dim=-1)
            total_lp = 0.0
            for idx, target_id in enumerate(answer_ids):
                pos = prompt_len - 1 + idx
                total_lp += float(log_probs[pos, target_id].item())

        return total_lp

    def answer_logprob_pair(
        self,
        prompt: str,
        answer_a: str,
        answer_b: str,
        fwd_hooks: Sequence[HookSpec] | None = None,
    ) -> tuple[float, float]:
        """Compute `(log P(answer_a | prompt), log P(answer_b | prompt))` in 1 forward pass when possible."""
        torch = self._torch
        hooks = list(fwd_hooks) if fwd_hooks is not None else []

        prompt_ids = self.tokenize(prompt, prepend_bos=self._spec.prepend_bos)
        seq_a, ans_a = self._prepare_answer_sequence(prompt_ids, prompt, answer_a)
        seq_b, ans_b = self._prepare_answer_sequence(prompt_ids, prompt, answer_b)
        prompt_len = len(prompt_ids)

        # Single-token answers (e.g. MCQ): both log-probs come from the exact same forward pass.
        if len(ans_a) == 1 and len(ans_b) == 1 and seq_a == seq_b:
            input_tensor = torch.tensor([seq_a], dtype=torch.long, device=self._device)
            with torch.no_grad():
                logits = self._model.run_with_hooks(input_tensor, fwd_hooks=hooks)
                log_probs = torch.log_softmax(logits[0, prompt_len - 1].float(), dim=-1)
                return float(log_probs[ans_a[0]].item()), float(log_probs[ans_b[0]].item())

        # Equal-length multi-token answers (e.g. arithmetic): stack into a [2, L] batch.
        if len(seq_a) == len(seq_b):
            input_tensor = torch.tensor([seq_a, seq_b], dtype=torch.long, device=self._device)
            with torch.no_grad():
                logits = self._model.run_with_hooks(input_tensor, fwd_hooks=hooks)
                lp_all = torch.log_softmax(logits.float(), dim=-1)
                lp_a = sum(
                    float(lp_all[0, prompt_len - 1 + i, tid].item())
                    for i, tid in enumerate(ans_a)
                )
                lp_b = sum(
                    float(lp_all[1, prompt_len - 1 + i, tid].item())
                    for i, tid in enumerate(ans_b)
                )
                return lp_a, lp_b

        return (
            self.answer_logprob(prompt, answer_a, fwd_hooks=hooks),
            self.answer_logprob(prompt, answer_b, fwd_hooks=hooks),
        )

    def run_with_cache(
        self,
        prompt: str,
        names_filter: Callable[[str], bool] | Sequence[str] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        torch = self._torch
        tokens = self._to_tokens(prompt, prepend_bos=self._spec.prepend_bos)

        if isinstance(names_filter, Sequence) and not isinstance(names_filter, str):
            allowed = set(names_filter)

            def _filter(name: str) -> bool:
                return name in allowed

            filter_arg: Any = _filter
        else:
            filter_arg = names_filter

        with torch.no_grad():
            logits, cache = self._model.run_with_cache(tokens, names_filter=filter_arg)
            cache_dict = {k: v.detach() for k, v in cache.items()}
            return logits.detach(), cache_dict

    def run_with_hooks(
        self,
        prompt: str,
        fwd_hooks: Sequence[HookSpec],
    ) -> Any:
        torch = self._torch
        tokens = self._to_tokens(prompt, prepend_bos=self._spec.prepend_bos)
        with torch.no_grad():
            logits = self._model.run_with_hooks(tokens, fwd_hooks=list(fwd_hooks))
            return logits.detach()


def generate_greedy_many(
    backend: ModelBackend,
    prompts: Sequence[str],
    max_new_tokens: int = 12,
    fwd_hooks: Sequence[HookSpec] | None = None,
    batch_size: int = 16,
) -> list[str]:
    """Generate greedy completions for many prompts, using exact-length batching when supported."""
    if not prompts:
        return []
    batch_fn = getattr(backend, "generate_greedy_batch", None)
    if callable(batch_fn):
        return list(
            batch_fn(
                prompts,
                max_new_tokens=max_new_tokens,
                fwd_hooks=fwd_hooks,
                batch_size=batch_size,
            )
        )
    return [
        backend.generate_greedy(p, max_new_tokens=max_new_tokens, fwd_hooks=fwd_hooks)
        for p in prompts
    ]
