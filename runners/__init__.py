"""GPU cloud execution runners for GlassChain (`glasschain` / `cot-faith`).

Provides zero-hack execution wrappers for:
- Modal (`runners/modal_runner.py`): scalable L4 / A10G / A100 cloud execution
  with persistent HuggingFace cache and result volumes plus parallel `.starmap()`.
- Google Colab (`runners/colab_runner.py`): single-GPU interactive execution
  with automatic dependency installation, GPU/bf16 checks, and manifest export.
"""

from __future__ import annotations

__all__ = [
    "CORE_MODELS",
    "SMALL_MODELS",
    "LARGE_MODELS",
]

SMALL_MODELS: tuple[str, ...] = (
    "gpt2-small",
    "qwen25-1.5b-instruct",
    "qwen25-math-1.5b-instruct",
    "gemma2-2b-it",
    "llama32-3b-instruct",
)

LARGE_MODELS: tuple[str, ...] = (
    "qwen25-7b-instruct",
    "qwen25-math-7b-instruct",
)

CORE_MODELS: tuple[str, ...] = (
    "qwen25-1.5b-instruct",
    "qwen25-7b-instruct",
    "gemma2-2b-it",
)
