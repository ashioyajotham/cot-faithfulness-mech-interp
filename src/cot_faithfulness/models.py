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
    dtype: Literal["float32", "bfloat16"]
    hf_revision: str = "main"
    prepend_bos: bool = True
    requires_hf_auth: bool = False
    min_vram_gb: int = 4
    notes: str = ""

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "gpt2-small": ModelSpec(
        key="gpt2-small",
        hf_model_id="gpt2",
        architecture_family="gpt2",
        num_params_billions=0.124,
        n_layers=12,
        n_heads=12,
        d_model=768,
        dtype="float32",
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
        dtype="bfloat16",
        min_vram_gb=8,
        notes="General-purpose instruct model at 1.5B scale (bfloat16).",
    ),
    "qwen25-7b-instruct": ModelSpec(
        key="qwen25-7b-instruct",
        hf_model_id="Qwen/Qwen2.5-7B-Instruct",
        architecture_family="qwen2.5",
        num_params_billions=7.62,
        n_layers=28,
        n_heads=28,
        d_model=3584,
        dtype="bfloat16",
        min_vram_gb=24,
        notes="General-purpose instruct model at 7B scale (bfloat16).",
    ),
    "qwen25-math-1.5b-instruct": ModelSpec(
        key="qwen25-math-1.5b-instruct",
        hf_model_id="Qwen/Qwen2.5-Math-1.5B-Instruct",
        architecture_family="qwen2.5-math",
        num_params_billions=1.54,
        n_layers=28,
        n_heads=12,
        d_model=1536,
        dtype="bfloat16",
        min_vram_gb=8,
        notes="Math-specialized 1.5B model (bfloat16).",
    ),
    "qwen25-math-7b-instruct": ModelSpec(
        key="qwen25-math-7b-instruct",
        hf_model_id="Qwen/Qwen2.5-Math-7B-Instruct",
        architecture_family="qwen2.5-math",
        num_params_billions=7.62,
        n_layers=28,
        n_heads=28,
        d_model=3584,
        dtype="bfloat16",
        min_vram_gb=24,
        notes="Math-specialized 7B model (bfloat16).",
    ),
    "gemma2-2b-it": ModelSpec(
        key="gemma2-2b-it",
        hf_model_id="google/gemma-2-2b-it",
        architecture_family="gemma2",
        num_params_billions=2.61,
        n_layers=26,
        n_heads=8,
        d_model=2304,
        dtype="bfloat16",
        requires_hf_auth=True,
        min_vram_gb=12,
        notes="Gemma-2 2B IT — strictly bfloat16 (never float16 due to logit softcapping overflow).",
    ),
    "llama32-3b-instruct": ModelSpec(
        key="llama32-3b-instruct",
        hf_model_id="meta-llama/Llama-3.2-3B-Instruct",
        architecture_family="llama3.2",
        num_params_billions=3.21,
        n_layers=28,
        n_heads=24,
        d_model=3072,
        dtype="bfloat16",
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
                "Install with: pip install 'cot-faithfulness[models]'"
            ) from exc

        self._torch = torch
        self._spec = get_model_spec(model_key)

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
        if resolved_device == "cpu" and torch_dtype == torch.bfloat16:
            # CPU supports bfloat16 on modern CPUs, keep spec dtype intact
            pass

        load_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "fold_ln": False,
            "center_writing_weights": False,
            "center_unembed": False,
        }
        if hf_revision is not None:
            load_kwargs["revision"] = hf_revision

        # CPU-first loading for larger models to avoid peak GPU memory spikes
        if self._spec.num_params_billions >= 1.5 and resolved_device != "cpu":
            self._model = HookedTransformer.from_pretrained(
                self._spec.hf_model_id,
                device="cpu",
                **load_kwargs,
            )
            self._model = self._model.to(resolved_device)
        else:
            self._model = HookedTransformer.from_pretrained(
                self._spec.hf_model_id,
                device=resolved_device,
                **load_kwargs,
            )

        self._model.eval()
        self._eos_token_id: int | None = getattr(self._model.tokenizer, "eos_token_id", None)

    @property
    def spec(self) -> ModelSpec:
        return self._spec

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
        torch = self._torch
        hooks = list(fwd_hooks) if fwd_hooks is not None else []
        tokens = self._to_tokens(prompt, prepend_bos=self._spec.prepend_bos)
        generated_ids: list[int] = []

        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = self._model.run_with_hooks(tokens, fwd_hooks=hooks)
                next_id = int(torch.argmax(logits[0, -1]).item())
                if self._eos_token_id is not None and next_id == self._eos_token_id:
                    break
                generated_ids.append(next_id)
                next_tok = torch.tensor([[next_id]], dtype=tokens.dtype, device=self._device)
                tokens = torch.cat([tokens, next_tok], dim=1)
                decoded_so_far = self._model.tokenizer.decode(
                    generated_ids, skip_special_tokens=True
                )
                if "\n" in decoded_so_far:
                    break

        return str(self._model.tokenizer.decode(generated_ids, skip_special_tokens=True))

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
        full_ids = self.tokenize(prompt + answer, prepend_bos=self._spec.prepend_bos)

        if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
            answer_ids = full_ids[len(prompt_ids) :]
            seq_ids = full_ids[:-1]
        else:
            answer_ids = self.tokenize(answer, prepend_bos=False)
            if not answer_ids:
                raise ValueError(f"Answer {answer!r} tokenized to zero tokens.")
            seq_ids = prompt_ids + answer_ids[:-1]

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
