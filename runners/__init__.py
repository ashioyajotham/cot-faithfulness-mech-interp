"""GPU cloud execution runners for GlassChain (`glasschain` / `cot-faith`).

Provides zero-hack execution wrappers for:
- Google Cloud Platform (`runners/gcloud_runner.py`): credit-safe serverless
  Vertex AI Custom Jobs (`--mode vertex`, default) and ephemeral Compute Engine
  VMs (`--mode gce`) with mandatory self-deletion, Spot GPU support, quota
  diagnostics, and GCS artifact sync — using zero extra Python dependencies.
- Modal (`runners/modal_runner.py`): scalable L4 / A10G / A100 cloud execution
  with persistent HuggingFace cache and result volumes plus parallel `.starmap()`.
- Google Colab (`runners/colab_runner.py`): single-GPU interactive execution
  with automatic dependency installation, GPU/bf16 checks, and manifest export.
"""

from __future__ import annotations

from runners.gcloud_runner import (
    DEFAULT_REGION as GCP_DEFAULT_REGION,
)
from runners.gcloud_runner import (
    GATED_MODELS,
    GCE_IMAGE_FAMILY,
    GCE_IMAGE_PROJECT,
    GPU_PROFILES,
    SUPPORTED_TASKS,
    VERTEX_PYTORCH_IMAGE,
    GPUProfile,
    estimate_run_cost,
    resolve_gpu_tier,
)

__all__ = [
    "CORE_MODELS",
    "SMALL_MODELS",
    "LARGE_MODELS",
    "GATED_MODELS",
    "SUPPORTED_TASKS",
    "GCP_DEFAULT_REGION",
    "GCP_GPU_PROFILES",
    "GPU_PROFILES",
    "GPUProfile",
    "VERTEX_PYTORCH_IMAGE",
    "GCE_IMAGE_FAMILY",
    "GCE_IMAGE_PROJECT",
    "estimate_run_cost",
    "resolve_gpu_tier",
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

GCP_GPU_PROFILES: dict[str, GPUProfile] = GPU_PROFILES
