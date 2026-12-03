"""Credit-safe Google Cloud Platform (GCP) GPU runner for GlassChain (`glasschain` / `cot-faith`).

Zero extra Python dependencies — uses only the Python standard library plus the
user's installed `gcloud` CLI. Designed to eliminate idle GPU billing burn via
two execution modes:

1. **Vertex AI Custom Jobs (`--mode vertex`, DEFAULT — Serverless, Zero Idle Burn)**
   Submits serverless GPU training jobs using Google's prebuilt PyTorch CUDA
   container (`us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest`),
   requiring zero Docker builds. Billing stops automatically the second the job
   exits. Supports `--spot` (`scheduling.strategy: SPOT`) for ~60% credit savings.

2. **Ephemeral Compute Engine VM (`--mode gce`)**
   Launches a Deep Learning VM (`pytorch-latest-gpu`) with a hardened `EXIT` trap
   that ALWAYS uploads logs and artifacts to Cloud Storage and **self-deletes the
   VM** (`gcloud compute instances delete ... --quiet || sudo shutdown -h now`)
   on success, failure, or `--max-runtime-minutes` timeout.

Examples
--------
Check GCP auth, APIs, bucket, and GPU quotas (read-only):
    python runners/gcloud_runner.py --check-quota --region us-central1 --bucket gs://my-glasschain-bucket

Dry-run a 20-pair L4 smoke test (~$0.07 on-demand, ~$0.02 spot):
    python runners/gcloud_runner.py --model qwen25-1.5b-instruct --task arithmetic \\
        --n-pairs 20 --bucket gs://my-glasschain-bucket --dry-run

Launch a 20-pair L4 smoke test on Vertex AI (Spot):
    python runners/gcloud_runner.py --model qwen25-1.5b-instruct --task arithmetic \\
        --n-pairs 20 --bucket gs://my-glasschain-bucket --spot

Launch all 3 core models x 2 tasks (6 jobs) in parallel on Vertex AI:
    python runners/gcloud_runner.py --all-core --all-tasks --n-pairs 500 \\
        --bucket gs://my-glasschain-bucket --spot

Run 7B on L4 (24 GB VRAM; bfloat16 weights ~15 GB) if A100 quota is pending:
    python runners/gcloud_runner.py --model qwen25-7b-instruct --task arithmetic \\
        --n-pairs 500 --gpu L4 --bucket gs://my-glasschain-bucket --spot

Sync completed artifacts from GCS, validate manifests, and refresh the web index:
    python runners/gcloud_runner.py --sync --bucket gs://my-glasschain-bucket \\
        --local-dir runs --update-web-index
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VERTEX_PYTORCH_IMAGE = (
    "us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest"
)
GCE_IMAGE_FAMILY = "pytorch-latest-gpu"
GCE_IMAGE_PROJECT = "deeplearning-platform-release"
DEFAULT_REGION = "us-central1"
DEFAULT_GIT_REPO = "https://github.com/ashioyajotham/cot-faithfulness-mech-interp.git"
DEFAULT_WEB_INDEX_PATH = Path("web/public/data/benchmark_index.json")
EXPLORER_URL = "https://ashioyajotham.github.io/cot-faithfulness-mech-interp/"

SMALL_MODELS: frozenset[str] = frozenset(
    {
        "gpt2-small",
        "qwen25-1.5b-instruct",
        "qwen25-math-1.5b-instruct",
        "gemma2-2b-it",
        "llama32-3b-instruct",
    }
)
LARGE_MODELS: frozenset[str] = frozenset(
    {
        "qwen25-7b-instruct",
        "qwen25-math-7b-instruct",
    }
)
CORE_MODELS: tuple[str, ...] = (
    "qwen25-1.5b-instruct",
    "qwen25-7b-instruct",
    "gemma2-2b-it",
)
GATED_MODELS: frozenset[str] = frozenset(
    {
        "gemma2-2b-it",
        "llama32-3b-instruct",
    }
)
SUPPORTED_TASKS: tuple[str, ...] = ("arithmetic", "hint_mcq")
SUPPORTED_MODES: tuple[str, ...] = ("vertex", "gce")

DEFAULT_SMALL_GPU = "L4"
DEFAULT_LARGE_GPU = "A100"


@dataclass(frozen=True)
class GPUProfile:
    """Google Cloud GPU machine profile and approximate credit burn rates."""

    name: str
    machine_type: str
    accelerator_type: str
    gce_accelerator_type: str
    accelerator_count: int
    vram_gb: int
    hourly_usd_ondemand: float
    hourly_usd_spot: float
    quota_metric: str
    preemptible_quota_metric: str


GPU_PROFILES: dict[str, GPUProfile] = {
    "L4": GPUProfile(
        name="L4",
        machine_type="g2-standard-4",
        accelerator_type="NVIDIA_L4",
        gce_accelerator_type="nvidia-l4",
        accelerator_count=1,
        vram_gb=24,
        hourly_usd_ondemand=0.80,
        hourly_usd_spot=0.25,
        quota_metric="NVIDIA_L4_GPUS",
        preemptible_quota_metric="PREEMPTIBLE_NVIDIA_L4_GPUS",
    ),
    "A100": GPUProfile(
        name="A100",
        machine_type="a2-highgpu-1g",
        accelerator_type="NVIDIA_TESLA_A100",
        gce_accelerator_type="nvidia-tesla-a100",
        accelerator_count=1,
        vram_gb=40,
        hourly_usd_ondemand=3.67,
        hourly_usd_spot=1.10,
        quota_metric="NVIDIA_A100_GPUS",
        preemptible_quota_metric="PREEMPTIBLE_NVIDIA_A100_GPUS",
    ),
    "A100-80GB": GPUProfile(
        name="A100-80GB",
        machine_type="a2-ultragpu-1g",
        accelerator_type="NVIDIA_A100_80GB",
        gce_accelerator_type="nvidia-a100-80gb",
        accelerator_count=1,
        vram_gb=80,
        hourly_usd_ondemand=5.00,
        hourly_usd_spot=1.50,
        quota_metric="NVIDIA_A100_80GB_GPUS",
        preemptible_quota_metric="PREEMPTIBLE_NVIDIA_A100_80GB_GPUS",
    ),
}

GPU_ALIASES: dict[str, str] = {
    "l4": "L4",
    "nvidia_l4": "L4",
    "nvidia-l4": "L4",
    "a100": "A100",
    "a100-40gb": "A100",
    "nvidia_tesla_a100": "A100",
    "nvidia-tesla-a100": "A100",
    "a100-80gb": "A100-80GB",
    "nvidia_a100_80gb": "A100-80GB",
    "nvidia-a100-80gb": "A100-80GB",
}

# Baseline compute duration (minutes for 500 arithmetic pairs on default GPU)
# plus fixed startup overhead (container boot + pip install + weight download).
_MODEL_TIMING_BASELINES: dict[str, tuple[float, float]] = {
    # model_key: (startup_minutes, compute_minutes_per_500_pairs_on_default_gpu)
    "gpt2-small": (3.0, 4.0),
    "qwen25-1.5b-instruct": (4.0, 15.0),
    "qwen25-math-1.5b-instruct": (4.0, 15.0),
    "gemma2-2b-it": (4.5, 20.0),
    "llama32-3b-instruct": (4.5, 23.0),
    "qwen25-7b-instruct": (5.5, 30.0),
    "qwen25-math-7b-instruct": (5.5, 30.0),
}


@dataclass(frozen=True)
class JobSpec:
    """Fully resolved specification for a single GCP GlassChain benchmark job."""

    model: str
    task: str
    n_pairs: int
    seed: int
    gpu: GPUProfile
    bucket: str
    region: str
    zone: str
    mode: str
    spot: bool
    max_runtime_minutes: int
    install_from_git: bool = False
    git_ref: str = "main"
    git_repo: str = DEFAULT_GIT_REPO
    project: str | None = None
    run_tag: str = ""

    @property
    def run_slug(self) -> str:
        return f"{self.task}_n{self.n_pairs}_s{self.seed}"

    @property
    def gcs_output_uri(self) -> str:
        return f"gs://{self.bucket}/glasschain/{self.model}/{self.run_slug}/"

    @property
    def display_name(self) -> str:
        return make_gcp_job_name(
            model=self.model,
            task=self.task,
            n_pairs=self.n_pairs,
            seed=self.seed,
            tag=self.run_tag,
        )


def is_large_model(model: str) -> bool:
    """Return True if the model defaults to the 40 GB+ A100 tier (e.g. 7B models)."""
    if model in SMALL_MODELS:
        return False
    if model in LARGE_MODELS:
        return True
    lowered = model.lower()
    return any(tag in lowered for tag in ("7b", "8b", "9b", "13b", "14b", "32b", "70b"))


def is_gated_model(model: str) -> bool:
    """Return True if the model requires HuggingFace Hub authentication (`HF_TOKEN`)."""
    if model in GATED_MODELS:
        return True
    lowered = model.lower()
    return "gemma" in lowered or "llama" in lowered


def normalize_bucket_name(bucket: str) -> str:
    """Strip `gs://` prefix and trailing slashes from a GCS bucket identifier."""
    cleaned = bucket.strip()
    if cleaned.startswith("gs://"):
        cleaned = cleaned[len("gs://") :]
    cleaned = cleaned.strip("/")
    if not cleaned:
        raise ValueError("GCS bucket name must not be empty.")
    if "/" in cleaned:
        # Allow users passing gs://bucket/prefix? Keep bucket clean and reject nested paths
        # so gs://<bucket>/glasschain/... remains consistent with --sync.
        raise ValueError(
            f"Expected a GCS bucket name (e.g. 'my-bucket' or 'gs://my-bucket'), got {bucket!r}."
        )
    return cleaned


def make_gcp_job_name(
    model: str,
    task: str,
    n_pairs: int,
    seed: int,
    tag: str = "",
) -> str:
    """Build a valid lowercase GCP resource name (<= 63 chars, `[a-z0-9-]`)."""
    raw = f"glasschain-{model}-{task}-n{n_pairs}-s{seed}"
    if tag:
        raw = f"{raw}-{tag}"
    sanitized = re.sub(r"[^a-z0-9-]+", "-", raw.lower())
    sanitized = re.sub(r"-{2,}", "-", sanitized).strip("-")
    if not sanitized or not sanitized[0].isalpha():
        sanitized = f"gc-{sanitized}"
    if len(sanitized) > 63:
        sanitized = sanitized[:63].rstrip("-")
    return sanitized


def resolve_gpu_tier(model: str, gpu_override: str | None = None) -> GPUProfile:
    """Select the GCP GPU profile for `model`, honoring any explicit `--gpu` override.

    Defaults to:
    - `L4` (`g2-standard-4`, 24 GB) for `<=3B` models.
    - `A100` (`a2-highgpu-1g`, 40 GB) for `7B` models.

    Explicitly allows `--gpu L4` for 7B models: 7B weights in `bfloat16` occupy
    ~15 GB VRAM and fit within L4's 24 GB when A100 quota is not yet approved.
    """
    if gpu_override:
        key = GPU_ALIASES.get(gpu_override.strip().lower())
        if key is None:
            valid = ", ".join(GPU_PROFILES)
            raise ValueError(
                f"Unsupported GPU tier {gpu_override!r}. Expected one of: {valid}."
            )
        return GPU_PROFILES[key]

    default_key = DEFAULT_LARGE_GPU if is_large_model(model) else DEFAULT_SMALL_GPU
    return GPU_PROFILES[default_key]


def estimate_run_cost(
    model: str,
    task: str,
    n_pairs: int,
    gpu: str | None = None,
    spot: bool = False,
) -> dict[str, Any]:
    """Return an honest runtime (minutes) and GCP credit burn (USD) estimate."""
    if task not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task {task!r}. Expected one of {SUPPORTED_TASKS}.")
    if n_pairs <= 0:
        raise ValueError(f"n_pairs must be positive, got {n_pairs}.")

    profile = resolve_gpu_tier(model, gpu_override=gpu)
    large = is_large_model(model)
    startup_min, base_500_min = _MODEL_TIMING_BASELINES.get(
        model, (5.5, 30.0) if large else (4.0, 18.0)
    )

    # Adjust throughput relative to the model's default GPU tier.
    if large:
        # Default baseline is A100 (40 GB).
        gpu_speed_factor = {
            "L4": 1.65,
            "A100": 1.0,
            "A100-80GB": 0.90,
        }[profile.name]
    else:
        # Default baseline is L4 (24 GB).
        gpu_speed_factor = {
            "L4": 1.0,
            "A100": 0.60,
            "A100-80GB": 0.55,
        }[profile.name]

    task_factor = 1.15 if task == "hint_mcq" else 1.0
    compute_min = base_500_min * (n_pairs / 500.0) * gpu_speed_factor * task_factor
    total_minutes = startup_min + compute_min

    ondemand_usd = (total_minutes / 60.0) * profile.hourly_usd_ondemand
    spot_usd = (total_minutes / 60.0) * profile.hourly_usd_spot
    hourly_rate = profile.hourly_usd_spot if spot else profile.hourly_usd_ondemand
    active_usd = spot_usd if spot else ondemand_usd

    return {
        "model": model,
        "task": task,
        "n_pairs": n_pairs,
        "gpu": profile.name,
        "machine_type": profile.machine_type,
        "accelerator_type": profile.accelerator_type,
        "vram_gb": profile.vram_gb,
        "spot": spot,
        "hourly_rate_usd": hourly_rate,
        "estimated_minutes": round(total_minutes, 1),
        "estimated_cost_usd": round(active_usd, 2),
        "estimated_cost_ondemand_usd": round(ondemand_usd, 2),
        "estimated_cost_spot_usd": round(spot_usd, 2),
    }


def _build_pip_install_cmd(job: JobSpec) -> str:
    if job.install_from_git:
        pkg_spec = f"glasschain[models] @ git+{job.git_repo}@{job.git_ref}"
    else:
        pkg_spec = "glasschain[models]"
    # Use `uv` inside the GPU container so dependency resolution finishes in ~15s
    # (avoiding multi-minute pip backtracking on transformers 5.x) while keeping
    # the container's pre-installed PyTorch/CUDA runtime intact.
    return (
        "pip install --no-cache-dir -q uv && "
        f"uv pip install --system --no-cache {shlex.quote(pkg_spec)} 'transformers>=4.44,<5.0'"
    )


def _build_gcs_upload_block(source_expr: str, dest_uri: str, *, ignore_errors: bool = False) -> str:
    quoted_dest = shlex.quote(dest_uri)
    suffix = " || true" if ignore_errors else ""
    return "\n".join(
        [
            "if command -v gcloud >/dev/null 2>&1; then",
            f"  gcloud storage cp -r {source_expr} {quoted_dest}{suffix}",
            "elif command -v gsutil >/dev/null 2>&1; then",
            f"  gsutil -m cp -r {source_expr} {quoted_dest}{suffix}",
            "else",
            '  echo "[glasschain] ERROR: Neither gcloud nor gsutil is available to upload artifacts." >&2',
            "  true" if ignore_errors else "  exit 1",
            "fi",
        ]
    )


def build_container_script(job: JobSpec) -> str:
    """Build the self-contained bash script executed inside the Vertex AI container."""
    pip_cmd = _build_pip_install_cmd(job)
    upload_block = _build_gcs_upload_block("/tmp/glasschain_out/*", job.gcs_output_uri)

    lines = [
        "set -euo pipefail",
        'export TOKENIZERS_PARALLELISM="false"',
        'export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"',
        'export OPENBLAS_NUM_THREADS="1"',
        'export OMP_NUM_THREADS="1"',
        'export MKL_NUM_THREADS="1"',
        'export NUMEXPR_NUM_THREADS="1"',
        'export HF_HOME="/tmp/hf_cache"',
        "mkdir -p /tmp/glasschain_out /tmp/hf_cache",
        'echo "[glasschain] Starting Vertex AI job: ' + job.display_name + '"',
        "nvidia-smi || true",
        pip_cmd,
        (
            "glasschain run "
            f"--model {shlex.quote(job.model)} "
            f"--task {shlex.quote(job.task)} "
            f"--n-pairs {job.n_pairs} "
            f"--seed {job.seed} "
            "--out /tmp/glasschain_out"
        ),
        "glasschain validate-manifest /tmp/glasschain_out/manifest.json",
        upload_block,
        f'echo "[glasschain] Uploaded verified artifacts to {job.gcs_output_uri}"',
    ]
    return "\n".join(lines) + "\n"


def build_vertex_job_config(
    job: JobSpec,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Build the Vertex AI CustomJobSpec dictionary for `gcloud ai custom-jobs create --config`."""
    env_vars: list[dict[str, str]] = [
        {"name": "TOKENIZERS_PARALLELISM", "value": "false"},
        {"name": "PYTORCH_CUDA_ALLOC_CONF", "value": "expandable_segments:True"},
        {"name": "OPENBLAS_NUM_THREADS", "value": "1"},
        {"name": "OMP_NUM_THREADS", "value": "1"},
        {"name": "MKL_NUM_THREADS", "value": "1"},
        {"name": "NUMEXPR_NUM_THREADS", "value": "1"},
        {"name": "HF_HOME", "value": "/tmp/hf_cache"},
    ]
    if hf_token:
        env_vars.append({"name": "HF_TOKEN", "value": hf_token})

    scheduling: dict[str, Any] = {
        "timeout": f"{job.max_runtime_minutes * 60}s",
        "restartJobOnWorkerRestart": False,
    }
    if job.spot:
        scheduling["strategy"] = "SPOT"

    script = build_container_script(job)

    return {
        "scheduling": scheduling,
        "workerPoolSpecs": [
            {
                "machineSpec": {
                    "machineType": job.gpu.machine_type,
                    "acceleratorType": job.gpu.accelerator_type,
                    "acceleratorCount": job.gpu.accelerator_count,
                },
                "replicaCount": 1,
                "containerSpec": {
                    "imageUri": VERTEX_PYTORCH_IMAGE,
                    "command": ["/bin/bash", "-lc"],
                    "args": [script],
                    "env": env_vars,
                },
            }
        ],
    }


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    # Safe bare YAML identifier/path check; quote everything else as JSON string (valid YAML 1.2).
    if (
        text
        and re.fullmatch(r"[A-Za-z0-9._/@+=:-]+", text)
        and text.lower() not in {"true", "false", "null", "yes", "no", "on", "off"}
        and not text.startswith("-")
        and not text.startswith(":")
        and ": " not in text
        and not re.fullmatch(r"-?\d+(\.\d+)?", text)
    ):
        return text
    return json.dumps(text)


def _dump_yaml_lines(
    value: Any,
    indent: int = 0,
    redact_env_names: frozenset[str] = frozenset(),
) -> list[str]:
    prefix = " " * indent
    if isinstance(value, dict):
        lines: list[str] = []
        is_redacted_env = (
            redact_env_names
            and isinstance(value.get("name"), str)
            and value["name"] in redact_env_names
        )
        for key, item in value.items():
            display_item = "***REDACTED***" if (is_redacted_env and key == "value") else item
            if isinstance(display_item, str) and "\n" in display_item:
                lines.append(f"{prefix}{key}: |")
                for subline in display_item.splitlines():
                    lines.append(f"{prefix}  {subline}" if subline else "")
            elif isinstance(display_item, (dict, list)) and display_item:
                lines.append(f"{prefix}{key}:")
                lines.extend(
                    _dump_yaml_lines(
                        display_item,
                        indent=indent + 2,
                        redact_env_names=redact_env_names,
                    )
                )
            elif isinstance(display_item, list):
                lines.append(f"{prefix}{key}: []")
            elif isinstance(display_item, dict):
                lines.append(f"{prefix}{key}: {{}}")
            else:
                lines.append(f"{prefix}{key}: {_yaml_scalar(display_item)}")
        return lines

    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, str) and "\n" in item:
                lines.append(f"{prefix}- |")
                for subline in item.splitlines():
                    lines.append(f"{prefix}  {subline}" if subline else "")
            elif isinstance(item, dict) and item:
                nested = _dump_yaml_lines(
                    item,
                    indent=indent + 2,
                    redact_env_names=redact_env_names,
                )
                lines.append(f"{prefix}- {nested[0].lstrip()}")
                lines.extend(nested[1:])
            elif isinstance(item, list) and item:
                lines.append(f"{prefix}-")
                lines.extend(
                    _dump_yaml_lines(
                        item,
                        indent=indent + 2,
                        redact_env_names=redact_env_names,
                    )
                )
            else:
                lines.append(f"{prefix}- {_yaml_scalar(item)}")
        return lines

    return [f"{prefix}{_yaml_scalar(value)}"]


def render_vertex_config_yaml(
    config: dict[str, Any],
    *,
    redact_secrets: bool = False,
) -> str:
    """Serialize a Vertex AI CustomJobSpec dictionary to clean YAML without PyYAML."""
    redact_names = frozenset({"HF_TOKEN"}) if redact_secrets else frozenset()
    return "\n".join(_dump_yaml_lines(config, redact_env_names=redact_names)) + "\n"


def build_vertex_command(job: JobSpec, config_path: str | Path) -> list[str]:
    """Build the `gcloud ai custom-jobs create` CLI command."""
    cmd = [
        "gcloud",
        "ai",
        "custom-jobs",
        "create",
        f"--region={job.region}",
        f"--display-name={job.display_name}",
        f"--config={config_path}",
    ]
    if job.project:
        cmd.append(f"--project={job.project}")
    return cmd


def build_gce_startup_script(
    job: JobSpec,
    hf_token: str | None = None,
    *,
    redact_secrets: bool = False,
) -> str:
    """Build a hardened GCE startup script with mandatory GCS upload + self-delete `EXIT` trap."""
    pip_cmd = _build_pip_install_cmd(job)
    upload_out = _build_gcs_upload_block(
        "/tmp/glasschain_out/*", job.gcs_output_uri, ignore_errors=True
    )
    upload_log = _build_gcs_upload_block(
        "/var/log/glasschain_runner.log", job.gcs_output_uri, ignore_errors=True
    )
    max_runtime_seconds = job.max_runtime_minutes * 60

    hf_export_line = ""
    if hf_token:
        rendered_token = "***REDACTED***" if redact_secrets else hf_token
        hf_export_line = f"export HF_TOKEN={shlex.quote(rendered_token)}\n"

    inner_script = "\n".join(
        [
            "set -euo pipefail",
            pip_cmd,
            (
                "glasschain run "
                f"--model {shlex.quote(job.model)} "
                f"--task {shlex.quote(job.task)} "
                f"--n-pairs {job.n_pairs} "
                f"--seed {job.seed} "
                "--out /tmp/glasschain_out"
            ),
            "glasschain validate-manifest /tmp/glasschain_out/manifest.json",
        ]
    )

    script = f"""#!/usr/bin/env bash
set -uo pipefail

LOG_FILE="/var/log/glasschain_runner.log"
OUT_DIR="/tmp/glasschain_out"
mkdir -p "$OUT_DIR" /tmp/hf_cache
exec > >(tee -a "$LOG_FILE") 2>&1

export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OPENBLAS_NUM_THREADS="1"
export OMP_NUM_THREADS="1"
export MKL_NUM_THREADS="1"
export NUMEXPR_NUM_THREADS="1"
export HF_HOME="/tmp/hf_cache"
{hf_export_line}
cleanup() {{
  local exit_code=$?
  set +e
  echo "[glasschain-gce] Exiting with status $exit_code; uploading logs and outputs to {job.gcs_output_uri}"
  if [ -d "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR" 2>/dev/null)" ]; then
{ _indent_block(upload_out, 4) }
  fi
  if [ -f "$LOG_FILE" ]; then
{ _indent_block(upload_log, 4) }
  fi

  INSTANCE_NAME="$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name || hostname)"
  ZONE_FULL="$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone || echo '')"
  ZONE="${{ZONE_FULL##*/}}"
  : "${{ZONE:={shlex.quote(job.zone)}}}"

  echo "[glasschain-gce] Self-deleting ephemeral VM $INSTANCE_NAME in zone $ZONE to prevent idle credit burn..."
  gcloud compute instances delete "$INSTANCE_NAME" --zone="$ZONE" --quiet || sudo shutdown -h now
}}
trap cleanup EXIT

echo "[glasschain-gce] Starting ephemeral job {job.display_name} (timeout: {job.max_runtime_minutes}m)"
nvidia-smi || true

timeout --signal=TERM --kill-after=60 {max_runtime_seconds} bash -lc {shlex.quote(inner_script)}
"""
    return script


def _indent_block(text: str, spaces: int) -> str:
    pad = " " * spaces
    return "\n".join(f"{pad}{line}" if line else "" for line in text.splitlines())


def build_gce_command(
    job: JobSpec,
    startup_script_path: str | Path,
    *,
    boot_disk_size_gb: int = 100,
) -> list[str]:
    """Build the `gcloud compute instances create` CLI command for an ephemeral GPU VM."""
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "create",
        job.display_name,
        f"--zone={job.zone}",
        f"--machine-type={job.gpu.machine_type}",
        f"--accelerator=type={job.gpu.gce_accelerator_type},count={job.gpu.accelerator_count}",
        f"--image-family={GCE_IMAGE_FAMILY}",
        f"--image-project={GCE_IMAGE_PROJECT}",
        f"--boot-disk-size={boot_disk_size_gb}GB",
        "--maintenance-policy=TERMINATE",
        "--scopes=cloud-platform",
        "--metadata=install-nvidia-driver=True",
        f"--metadata-from-file=startup-script={startup_script_path}",
    ]
    if job.spot:
        cmd.extend(
            [
                "--provisioning-model=SPOT",
                "--instance-termination-action=DELETE",
            ]
        )
    if job.project:
        cmd.append(f"--project={job.project}")
    return cmd


def expand_jobs(
    *,
    model: str,
    task: str,
    n_pairs: int,
    seed: int,
    bucket: str,
    region: str = DEFAULT_REGION,
    zone: str | None = None,
    mode: str = "vertex",
    gpu_override: str | None = None,
    spot: bool = False,
    all_core: bool = False,
    all_tasks: bool = False,
    max_runtime_minutes: int = 120,
    install_from_git: bool = False,
    git_ref: str = "main",
    git_repo: str = DEFAULT_GIT_REPO,
    project: str | None = None,
    run_tag: str = "",
) -> list[JobSpec]:
    """Expand single or multi-job CLI options into concrete `JobSpec` entries."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode {mode!r}. Expected one of {SUPPORTED_MODES}.")
    if n_pairs <= 0:
        raise ValueError(f"n_pairs must be positive, got {n_pairs}.")
    if max_runtime_minutes <= 0:
        raise ValueError(
            f"max_runtime_minutes must be positive, got {max_runtime_minutes}."
        )

    tasks_to_run = list(SUPPORTED_TASKS) if all_tasks else [task]
    for t in tasks_to_run:
        if t not in SUPPORTED_TASKS:
            raise ValueError(f"Unsupported task {t!r}. Expected one of {SUPPORTED_TASKS}.")

    models_to_run = list(CORE_MODELS) if all_core else [model]
    normalized_bucket = normalize_bucket_name(bucket)
    resolved_zone = zone or f"{region}-a"

    jobs: list[JobSpec] = []
    for m in models_to_run:
        gpu_profile = resolve_gpu_tier(m, gpu_override=gpu_override)
        for t in tasks_to_run:
            jobs.append(
                JobSpec(
                    model=m,
                    task=t,
                    n_pairs=n_pairs,
                    seed=seed,
                    gpu=gpu_profile,
                    bucket=normalized_bucket,
                    region=region,
                    zone=resolved_zone,
                    mode=mode,
                    spot=spot,
                    max_runtime_minutes=max_runtime_minutes,
                    install_from_git=install_from_git,
                    git_ref=git_ref,
                    git_repo=git_repo,
                    project=project,
                    run_tag=run_tag,
                )
            )
    return jobs


def _run_gcloud_readonly(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def run_quota_check(
    *,
    region: str = DEFAULT_REGION,
    bucket: str | None = None,
    project: str | None = None,
) -> int:
    """Run read-only `gcloud` checks for auth, project, APIs, bucket, and GPU quotas."""
    print("=== GlassChain GCP Pre-Flight & Quota Diagnostic ===")
    blocking_failures = 0

    gcloud_path = shutil.which("gcloud")
    if not gcloud_path:
        print("[FAIL] gcloud CLI: Not found on PATH.")
        print("       Install Google Cloud SDK: https://cloud.google.com/sdk/docs/install")
        return 1
    print(f"[PASS] gcloud CLI: {gcloud_path}")

    rc, acct, _ = _run_gcloud_readonly(
        ["gcloud", "auth", "list", "--filter=status:ACTIVE", "--format=value(account)"]
    )
    if rc == 0 and acct:
        active_account = acct.splitlines()[0].strip()
        print(f"[PASS] Active account: {active_account}")
    else:
        blocking_failures += 1
        print("[FAIL] Active account: Not authenticated. Run: gcloud auth login")

    resolved_project = project
    if not resolved_project:
        rc, proj_out, _ = _run_gcloud_readonly(["gcloud", "config", "get-value", "project"])
        if rc == 0 and proj_out and proj_out != "(unset)":
            resolved_project = proj_out.splitlines()[0].strip()

    if resolved_project:
        print(f"[PASS] Active project: {resolved_project}")
    else:
        blocking_failures += 1
        print(
            "[FAIL] Active project: Not set. Run: gcloud config set project YOUR_PROJECT_ID"
        )

    print(f"[INFO] Target region:  {region}")

    if resolved_project:
        rc, apis_out, err = _run_gcloud_readonly(
            [
                "gcloud",
                "services",
                "list",
                "--enabled",
                f"--project={resolved_project}",
                "--format=value(config.name)",
            ]
        )
        if rc == 0:
            enabled = {line.strip() for line in apis_out.splitlines() if line.strip()}
            for api, label in (
                ("aiplatform.googleapis.com", "Vertex AI API (--mode vertex)"),
                ("compute.googleapis.com", "Compute Engine API (--mode gce)"),
            ):
                if api in enabled:
                    print(f"[PASS] API enabled:    {api} ({label})")
                else:
                    print(
                        f"[WARN] API disabled:   {api} ({label}) -> "
                        f"gcloud services enable {api} --project={resolved_project}"
                    )
        else:
            print(f"[WARN] Enabled APIs:   Could not query ({err or 'unknown error'})")

    if bucket:
        try:
            bname = normalize_bucket_name(bucket)
        except ValueError as exc:
            blocking_failures += 1
            print(f"[FAIL] GCS bucket:     {exc}")
        else:
            bucket_cmd = [
                "gcloud",
                "storage",
                "buckets",
                "describe",
                f"gs://{bname}",
                "--format=value(name)",
            ]
            if resolved_project:
                bucket_cmd.append(f"--project={resolved_project}")
            rc, out, err = _run_gcloud_readonly(bucket_cmd)
            if rc == 0 and out:
                print(f"[PASS] GCS bucket:     gs://{bname} (accessible)")
            else:
                print(
                    f"[WARN] GCS bucket:     gs://{bname} not accessible ({err or 'not found'}) -> "
                    f"gcloud storage buckets create gs://{bname} --location={region}"
                )
    else:
        print(
            "[INFO] GCS bucket:     Pass --bucket gs://<bucket> to verify artifact bucket access."
        )

    if resolved_project:
        rc, quota_json, err = _run_gcloud_readonly(
            [
                "gcloud",
                "compute",
                "regions",
                "describe",
                region,
                f"--project={resolved_project}",
                "--format=json",
            ]
        )
        if rc == 0 and quota_json:
            try:
                region_data = json.loads(quota_json)
                quotas = {
                    q.get("metric"): (q.get("usage", 0), q.get("limit", 0))
                    for q in region_data.get("quotas", [])
                    if isinstance(q, dict)
                }
                target_metrics = (
                    "NVIDIA_L4_GPUS",
                    "PREEMPTIBLE_NVIDIA_L4_GPUS",
                    "NVIDIA_A100_GPUS",
                    "PREEMPTIBLE_NVIDIA_A100_GPUS",
                    "NVIDIA_A100_80GB_GPUS",
                )
                print(f"\nCompute Engine GPU Quotas in {region}:")
                for metric in target_metrics:
                    if metric in quotas:
                        usage, limit = quotas[metric]
                        status = "PASS" if float(limit) >= 1 else "WARN"
                        print(f"  [{status}] {metric:<30} usage={usage} / limit={limit}")
                    else:
                        print(f"  [INFO] {metric:<30} not listed in region {region}")
            except json.JSONDecodeError:
                print("[WARN] GPU quotas:     Could not parse region quota JSON.")
        else:
            print(
                f"[WARN] GPU quotas:     Could not query Compute Engine quotas in {region} "
                f"({err or 'Compute Engine API may be disabled'})."
            )

        print(
            "\nNote: Vertex AI Custom Training (`--mode vertex`) tracks separate per-region "
            "training GPU quotas.\n"
            "      Inspect or request increases in Cloud Console -> IAM & Admin -> Quotas "
            "(filter: aiplatform.googleapis.com)."
        )

    return 1 if blocking_failures else 0


def _resolve_glasschain_cli() -> list[str]:
    cli_bin = shutil.which("glasschain") or shutil.which("cot-faith")
    if cli_bin:
        return [cli_bin]
    return [sys.executable, "-m", "cot_faithfulness.cli"]


def sync_results(
    *,
    bucket: str,
    local_dir: Path,
    update_web_index: bool = False,
    web_index_path: Path = DEFAULT_WEB_INDEX_PATH,
    dry_run: bool = False,
) -> int:
    """Download GCS artifacts to `local_dir`, validate manifests, and optionally rebuild web index."""
    bname = normalize_bucket_name(bucket)
    gcs_root = f"gs://{bname}/glasschain"

    if shutil.which("gcloud"):
        sync_cmd = ["gcloud", "storage", "rsync", "-r", gcs_root, str(local_dir)]
    elif shutil.which("gsutil"):
        sync_cmd = ["gsutil", "-m", "rsync", "-r", gcs_root, str(local_dir)]
    elif dry_run:
        sync_cmd = ["gcloud", "storage", "rsync", "-r", gcs_root, str(local_dir)]
    else:
        print(
            "Error: Neither `gcloud` nor `gsutil` found on PATH for --sync.",
            file=sys.stderr,
        )
        return 1

    cli = _resolve_glasschain_cli()

    if dry_run:
        print("=== GlassChain GCS Sync Dry-Run ===")
        print(f"  1. Sync artifacts:     {shlex.join(sync_cmd)}")
        print(
            f"  2. Validate manifests: {shlex.join([*cli, 'validate-manifest', f'{local_dir}/**/manifest.json'])}"
        )
        if update_web_index:
            print(
                "  3. Update web index:   "
                f"{shlex.join([*cli, 'compare', f'{local_dir}/**/manifest.json', '--output-index', str(web_index_path)])}"
            )
        return 0

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[gcp-sync] Downloading artifacts from {gcs_root} -> {local_dir} ...")
    subprocess.run(sync_cmd, check=True)

    manifests = sorted(local_dir.rglob("manifest.json"))
    if not manifests:
        print(f"[gcp-sync] No manifest.json files found under {local_dir}.", file=sys.stderr)
        return 1

    manifest_strs = [str(p) for p in manifests]
    validate_cmd = [*cli, "validate-manifest", *manifest_strs]
    print(f"[gcp-sync] Validating {len(manifests)} manifest(s)...")
    subprocess.run(validate_cmd, check=True)

    if update_web_index:
        compare_cmd = [
            *cli,
            "compare",
            *manifest_strs,
            "--output-index",
            str(web_index_path),
        ]
        print(f"[gcp-sync] Updating web benchmark index -> {web_index_path} ...")
        subprocess.run(compare_cmd, check=True)

    print(f"\n[gcp-sync] Synced & validated {len(manifests)} run(s) in {local_dir}.")
    print(f"           Drag-and-drop any manifest.json into {EXPLORER_URL}")
    return 0


def _emit_job_warnings(jobs: Sequence[JobSpec], hf_token: str | None) -> list[str]:
    warnings_out: list[str] = []
    gated_in_batch = sorted({j.model for j in jobs if is_gated_model(j.model)})
    if gated_in_batch and not hf_token:
        warnings_out.append(
            f"WARNING: Gated model(s) {', '.join(gated_in_batch)} selected, but HF_TOKEN is not set. "
            "Export HF_TOKEN=hf_... (after accepting the model license on HuggingFace) or the run will fail to download weights."
        )

    l4_large = sorted({j.model for j in jobs if is_large_model(j.model) and j.gpu.name == "L4"})
    if l4_large:
        warnings_out.append(
            f"NOTE: Running 7B model(s) {', '.join(l4_large)} on L4 (24 GB VRAM). "
            "7B weights in bfloat16 take ~15 GB and fit on L4 when A100 quota is unavailable, "
            "at ~1.65x wall-time vs A100."
        )
    return warnings_out


def _submit_single_job(
    job: JobSpec,
    hf_token: str | None,
    boot_disk_size_gb: int,
) -> tuple[JobSpec, int, str, str]:
    with tempfile.TemporaryDirectory(prefix="glasschain_gcp_") as tmpdir:
        tmp_path = Path(tmpdir)
        if job.mode == "vertex":
            config = build_vertex_job_config(job, hf_token=hf_token)
            config_file = tmp_path / f"{job.display_name}.yaml"
            config_file.write_text(
                render_vertex_config_yaml(config, redact_secrets=False),
                encoding="utf-8",
            )
            cmd = build_vertex_command(job, config_file)
        else:
            startup_script = build_gce_startup_script(
                job, hf_token=hf_token, redact_secrets=False
            )
            script_file = tmp_path / f"{job.display_name}_startup.sh"
            script_file.write_text(startup_script, encoding="utf-8")
            cmd = build_gce_command(
                job,
                script_file,
                boot_disk_size_gb=boot_disk_size_gb,
            )

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return job, proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _print_dry_run(
    jobs: Sequence[JobSpec],
    hf_token: str | None,
    boot_disk_size_gb: int,
) -> None:
    estimates = [
        estimate_run_cost(
            model=j.model,
            task=j.task,
            n_pairs=j.n_pairs,
            gpu=j.gpu.name,
            spot=j.spot,
        )
        for j in jobs
    ]
    total_usd = round(sum(e["estimated_cost_usd"] for e in estimates), 2)
    max_minutes = max(e["estimated_minutes"] for e in estimates)
    sum_minutes = round(sum(e["estimated_minutes"] for e in estimates), 1)
    pricing_label = "SPOT (~60-70% off)" if jobs[0].spot else "ON-DEMAND"

    print("=== GlassChain GCP Dry-Run Plan ===")
    print(f"  Mode:            {jobs[0].mode}")
    print(f"  Pricing tier:    {pricing_label}")
    print(f"  Region / Zone:   {jobs[0].region} / {jobs[0].zone}")
    print(f"  GCS Bucket:      gs://{jobs[0].bucket}")
    print(f"  Jobs queued:     {len(jobs)}")
    print(f"  Est. wall time:  ~{max_minutes:.1f} min (parallel) | ~{sum_minutes:.1f} GPU-min total")
    print(f"  Est. credit burn: ~${total_usd:.2f} USD")

    for idx, (job, est) in enumerate(zip(jobs, estimates, strict=True), start=1):
        print(
            f"\n--- Job {idx}/{len(jobs)}: {job.model} [{job.task}] "
            f"(n={job.n_pairs}, seed={job.seed}) ---"
        )
        print(
            f"  GPU:       {job.gpu.name} ({job.gpu.machine_type}, "
            f"{job.gpu.accelerator_type}, {job.gpu.vram_gb} GB VRAM)"
        )
        print(
            f"  Estimate:  ~{est['estimated_minutes']:.1f} min | "
            f"~${est['estimated_cost_usd']:.2f} USD "
            f"(${est['hourly_rate_usd']:.2f}/hr; on-demand ~${est['estimated_cost_ondemand_usd']:.2f}, "
            f"spot ~${est['estimated_cost_spot_usd']:.2f})"
        )
        print(f"  Output:    {job.gcs_output_uri}")

        if job.mode == "vertex":
            placeholder_cfg = f"/tmp/{job.display_name}.yaml"
            cmd = build_vertex_command(job, placeholder_cfg)
            print(f"  Command:   {shlex.join(cmd)}")
            cfg = build_vertex_job_config(job, hf_token=hf_token)
            print("\n  # Generated Vertex AI CustomJobSpec YAML:")
            for line in render_vertex_config_yaml(cfg, redact_secrets=True).splitlines():
                print(f"  {line}")
        else:
            placeholder_script = f"/tmp/{job.display_name}_startup.sh"
            cmd = build_gce_command(
                job,
                placeholder_script,
                boot_disk_size_gb=boot_disk_size_gb,
            )
            print(f"  Command:   {shlex.join(cmd)}")
            script = build_gce_startup_script(job, hf_token=hf_token, redact_secrets=True)
            print("\n  # Generated Ephemeral GCE Startup Script (auto-deletes on EXIT):")
            for line in script.splitlines():
                print(f"  {line}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gcloud_runner.py",
        description=(
            "Credit-safe Google Cloud GPU runner for GlassChain (Vertex AI Custom Jobs "
            "and Ephemeral Compute Engine VMs with mandatory self-deletion)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=SUPPORTED_MODES,
        default="vertex",
        help="Execution mode: 'vertex' (serverless Custom Jobs, default) or 'gce' (ephemeral VM).",
    )
    parser.add_argument(
        "--model",
        default="qwen25-1.5b-instruct",
        help="Registered GlassChain model key (default: qwen25-1.5b-instruct).",
    )
    parser.add_argument(
        "--task",
        choices=SUPPORTED_TASKS,
        default="arithmetic",
        help="Contrastive faithfulness task (default: arithmetic).",
    )
    parser.add_argument(
        "--n-pairs",
        type=int,
        default=500,
        help="Number of contrastive pairs to generate & evaluate (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--all-core",
        action="store_true",
        help="Expand models to the 3 core models (qwen25-1.5b-instruct, qwen25-7b-instruct, gemma2-2b-it).",
    )
    parser.add_argument(
        "--all-tasks",
        action="store_true",
        help="Expand tasks to both supported tasks (arithmetic, hint_mcq).",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="Optional GPU override: L4 (24 GB, also allowed for 7B), A100 (40 GB), or A100-80GB (80 GB).",
    )
    parser.add_argument(
        "--spot",
        action="store_true",
        help="Use Spot / Preemptible GPUs (~60-70%% credit savings).",
    )
    parser.add_argument(
        "--bucket",
        default=os.environ.get("GLASSCHAIN_GCS_BUCKET"),
        help="GCS bucket for artifact storage (e.g. gs://my-bucket or my-bucket; env: GLASSCHAIN_GCS_BUCKET).",
    )
    parser.add_argument(
        "--region",
        default=DEFAULT_REGION,
        help=f"GCP region for Vertex AI / quota checks (default: {DEFAULT_REGION}).",
    )
    parser.add_argument(
        "--zone",
        default=None,
        help="GCP zone for --mode gce (default: <region>-a).",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Optional GCP project ID (defaults to active `gcloud config` project).",
    )
    parser.add_argument(
        "--max-runtime-minutes",
        type=int,
        default=120,
        help="Hard job/VM runtime cap in minutes to prevent credit leaks (default: 120).",
    )
    parser.add_argument(
        "--boot-disk-size-gb",
        type=int,
        default=100,
        help="Boot disk size in GB for --mode gce (default: 100).",
    )
    parser.add_argument(
        "--install-from-git",
        action="store_true",
        help="Install glasschain[models] directly from GitHub instead of PyPI.",
    )
    parser.add_argument(
        "--git-ref",
        default="main",
        help="Git branch/tag/commit when --install-from-git is set (default: main).",
    )
    parser.add_argument(
        "--git-repo",
        default=DEFAULT_GIT_REPO,
        help=f"Git repo URL when --install-from-git is set (default: {DEFAULT_GIT_REPO}).",
    )
    parser.add_argument(
        "--run-tag",
        default="",
        help="Optional short suffix appended to GCP job/VM display names to avoid name collisions.",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Optional HuggingFace token for gated models (defaults to HF_TOKEN env var).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact gcloud commands, generated YAML/startup script, and credit estimates without executing.",
    )
    parser.add_argument(
        "--check-quota",
        action="store_true",
        help="Run read-only gcloud diagnostics (auth, project, APIs, bucket, GPU quotas) and exit.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Download artifacts from gs://<bucket>/glasschain/ to --local-dir and validate manifests.",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=Path("runs"),
        help="Local destination directory for --sync (default: runs).",
    )
    parser.add_argument(
        "--update-web-index",
        action="store_true",
        help="When --sync is set, run `glasschain compare` to refresh web/public/data/benchmark_index.json.",
    )
    parser.add_argument(
        "--web-index-path",
        type=Path,
        default=DEFAULT_WEB_INDEX_PATH,
        help=f"Target BenchmarkIndex JSON path for --update-web-index (default: {DEFAULT_WEB_INDEX_PATH}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    saved_cfg = None
    try:
        from cot_faithfulness.credentials import load_compute_config, resolve_secret

        saved_cfg = load_compute_config()
    except Exception:
        resolve_secret = None  # type: ignore[assignment]

    if not args.project and saved_cfg and saved_cfg.gcp_project:
        args.project = saved_cfg.gcp_project
    if not args.bucket and saved_cfg and saved_cfg.gcs_bucket:
        args.bucket = saved_cfg.gcs_bucket
    if args.region == DEFAULT_REGION and saved_cfg and saved_cfg.gcp_region:
        args.region = saved_cfg.gcp_region

    if args.check_quota:
        return run_quota_check(
            region=args.region,
            bucket=args.bucket,
            project=args.project,
        )

    if args.sync:
        if not args.bucket:
            parser.error("--sync requires --bucket gs://<bucket> (or GLASSCHAIN_GCS_BUCKET).")
        return sync_results(
            bucket=args.bucket,
            local_dir=args.local_dir,
            update_web_index=args.update_web_index,
            web_index_path=args.web_index_path,
            dry_run=args.dry_run,
        )

    bucket_value = args.bucket
    if not bucket_value:
        if args.dry_run:
            bucket_value = "your-glasschain-bucket"
            print(
                "[gcp] Note: --bucket not specified; using placeholder "
                "'gs://your-glasschain-bucket' for --dry-run preview.",
                file=sys.stderr,
            )
        else:
            parser.error(
                "--bucket gs://<bucket> (or GLASSCHAIN_GCS_BUCKET env var) is required to launch GCP jobs."
            )

    try:
        jobs = expand_jobs(
            model=args.model,
            task=args.task,
            n_pairs=args.n_pairs,
            seed=args.seed,
            bucket=bucket_value,
            region=args.region,
            zone=args.zone,
            mode=args.mode,
            gpu_override=args.gpu,
            spot=args.spot,
            all_core=args.all_core,
            all_tasks=args.all_tasks,
            max_runtime_minutes=args.max_runtime_minutes,
            install_from_git=args.install_from_git,
            git_ref=args.git_ref,
            git_repo=args.git_repo,
            project=args.project,
            run_tag=args.run_tag,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if resolve_secret is not None:
        hf_token = resolve_secret("HF_TOKEN", explicit=args.hf_token).value
    else:
        hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    for warning_msg in _emit_job_warnings(jobs, hf_token=hf_token):
        print(warning_msg, file=sys.stderr)

    if args.dry_run:
        _print_dry_run(jobs, hf_token=hf_token, boot_disk_size_gb=args.boot_disk_size_gb)
        return 0

    if not shutil.which("gcloud"):
        print(
            "Error: `gcloud` CLI not found on PATH. Install Google Cloud SDK and run `gcloud auth login`.",
            file=sys.stderr,
        )
        return 1

    estimates = [
        estimate_run_cost(
            model=j.model,
            task=j.task,
            n_pairs=j.n_pairs,
            gpu=j.gpu.name,
            spot=j.spot,
        )
        for j in jobs
    ]
    total_usd = round(sum(e["estimated_cost_usd"] for e in estimates), 2)
    print(
        f"[gcp] Submitting {len(jobs)} job(s) via mode={args.mode} "
        f"(spot={args.spot}, est. total ~${total_usd:.2f} USD)..."
    )

    failures = 0
    max_workers = min(len(jobs), 6)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(_submit_single_job, job, hf_token, args.boot_disk_size_gb): job
            for job in jobs
        }
        for future in as_completed(future_map):
            job, rc, stdout, stderr = future.result()
            if rc == 0:
                print(f"[OK]   {job.display_name} -> {job.gcs_output_uri}")
                if stdout:
                    print(f"       {stdout}")
            else:
                failures += 1
                print(
                    f"[FAIL] {job.display_name} (exit {rc}): {stderr or stdout}",
                    file=sys.stderr,
                )

    if failures:
        print(
            f"\n[gcp] {failures}/{len(jobs)} job submission(s) failed.",
            file=sys.stderr,
        )
        return 1

    print("\nNext steps:")
    if args.mode == "vertex":
        print(
            f"  1. Monitor jobs: gcloud ai custom-jobs list --region={args.region}"
        )
    else:
        print(
            f"  1. Monitor VMs:  gcloud compute instances list --zones={jobs[0].zone}"
        )
    print(
        "  2. Sync & validate once finished:\n"
        f"     python runners/gcloud_runner.py --sync --bucket gs://{jobs[0].bucket} "
        "--local-dir runs --update-web-index"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
