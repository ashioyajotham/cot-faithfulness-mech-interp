"""Modal GPU runner for GlassChain (`glasschain` / `cot-faith`).

Runs full mechanistic interpretability benchmarks on cloud GPUs with:
- Persistent Modal Volumes for HuggingFace weights (`/cache/huggingface`) and
  output artifacts (`/results`).
- Automatic GPU tiering: `L4` (or `A10G`) for <=3B models and `A100-40GB`
  (or `A100-80GB`) for 7B models.
- Optional HuggingFace authentication via `modal.Secret.from_name("huggingface-secret")`
  for gated models (`gemma2-2b-it`, `llama32-3b-instruct`).
- Parallel core-suite replication (`--all-core`) via Modal `.starmap()`.

Examples
--------
Smoke test (20 pairs on L4):
    modal run runners/modal_runner.py --model qwen25-1.5b-instruct --task arithmetic --n-pairs 20

Single full run (500 pairs on A100-40GB):
    modal run runners/modal_runner.py --model qwen25-7b-instruct --task arithmetic --n-pairs 500

Full 3-model core replication in parallel:
    modal run runners/modal_runner.py --all-core --task arithmetic --n-pairs 500

Full 3-model x 2-task replication in parallel:
    modal run runners/modal_runner.py --all-core --all-tasks --n-pairs 500
"""

from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

APP_NAME = "glasschain"
HF_CACHE_MOUNT = "/cache/huggingface"
RESULTS_MOUNT = "/results"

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
SUPPORTED_TASKS: tuple[str, ...] = ("arithmetic", "hint_mcq")

DEFAULT_SMALL_GPU = "L4"
DEFAULT_LARGE_GPU = "A100-40GB"
VALID_SMALL_GPUS: frozenset[str] = frozenset({"L4", "A10G"})
VALID_LARGE_GPUS: frozenset[str] = frozenset({"A100-40GB", "A100-80GB"})


def _build_secrets() -> list[modal.Secret]:
    """Attach optional HuggingFace credentials for gated models (Gemma 2 / Llama 3.2).

    Resolution order:
    1. If `GLASSCHAIN_SKIP_HF_SECRET=1`, run without HF secrets (works for ungated Qwen models).
    2. If `HF_TOKEN` is present in the local shell environment, forward it directly.
    3. Otherwise attach the named Modal Secret `huggingface-secret` (overridable via
       `GLASSCHAIN_HF_SECRET`).
    """
    if os.environ.get("GLASSCHAIN_SKIP_HF_SECRET") == "1":
        return []
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        return [modal.Secret.from_dict({"HF_TOKEN": hf_token})]
    secret_name = os.environ.get("GLASSCHAIN_HF_SECRET", "huggingface-secret")
    return [modal.Secret.from_name(secret_name)]


app = modal.App(APP_NAME)

hf_cache_vol = modal.Volume.from_name("glasschain-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("glasschain-results", create_if_missing=True)

VOLUMES: dict[str, modal.Volume] = {
    HF_CACHE_MOUNT: hf_cache_vol,
    RESULTS_MOUNT: results_vol,
}
SECRETS: list[modal.Secret] = _build_secrets()

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .env(
        {
            "HF_HOME": HF_CACHE_MOUNT,
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file("pyproject.toml", "/root/repo/pyproject.toml", copy=True)
    .add_local_file("README.md", "/root/repo/README.md", copy=True)
    .add_local_dir("src", "/root/repo/src", copy=True)
    .run_commands(
        "pip install --no-cache-dir --upgrade pip",
        "pip install --no-cache-dir -e '/root/repo[models]'",
    )
)


def is_large_model(model: str) -> bool:
    """Return True if the model requires a 40GB+ GPU tier (e.g. 7B models)."""
    if model in SMALL_MODELS:
        return False
    if model in LARGE_MODELS:
        return True
    lowered = model.lower()
    return any(tag in lowered for tag in ("7b", "8b", "9b", "14b", "13b", "32b", "70b"))


def _execute_benchmark(
    model: str,
    task: str,
    n_pairs: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Run `glasschain run`, validate the manifest, commit volumes, and return payloads."""
    if task not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task {task!r}. Expected one of {SUPPORTED_TASKS}.")

    run_slug = f"{task}_n{n_pairs}_s{seed}"
    volume_out_dir = Path(RESULTS_MOUNT) / model / run_slug
    volume_out_dir.mkdir(parents=True, exist_ok=True)

    run_cmd = [
        "glasschain",
        "run",
        "--model",
        model,
        "--task",
        task,
        "--n-pairs",
        str(n_pairs),
        "--seed",
        str(seed),
        "--out",
        str(volume_out_dir),
    ]
    print(f"[modal] Running: {' '.join(run_cmd)}", flush=True)
    subprocess.run(run_cmd, check=True)

    manifest_path = volume_out_dir / "manifest.json"
    dataset_path = volume_out_dir / "dataset.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Expected manifest not found at {manifest_path}")

    validate_cmd = ["glasschain", "validate-manifest", str(manifest_path)]
    print(f"[modal] Validating: {' '.join(validate_cmd)}", flush=True)
    subprocess.run(validate_cmd, check=True)

    # Persist both HF model weights and benchmark outputs to Modal Volumes.
    hf_cache_vol.commit()
    results_vol.commit()

    manifest_text = manifest_path.read_text(encoding="utf-8")
    dataset_text = dataset_path.read_text(encoding="utf-8") if dataset_path.exists() else ""
    manifest_data = json.loads(manifest_text)

    dataset_summary = manifest_data.get("dataset", {})
    probing_summary = manifest_data.get("probing", {}).get("circuit_linear", {})
    intervention_summary = manifest_data.get("intervention", {})

    return {
        "model": model,
        "task": task,
        "n_pairs": n_pairs,
        "seed": seed,
        "volume_dir": str(volume_out_dir),
        "manifest_json": manifest_text,
        "dataset_jsonl": dataset_text,
        "summary": {
            "n_valid": dataset_summary.get("n_valid"),
            "unfaithful_rate": dataset_summary.get("unfaithful_rate"),
            "circuit_auc": probing_summary.get("auc"),
            "best_flip_rate": intervention_summary.get("best_flip_rate"),
            "best_lift_over_random": intervention_summary.get("best_lift_over_random"),
        },
    }


@app.function(
    image=image,
    gpu=DEFAULT_SMALL_GPU,
    timeout=3600,
    volumes=VOLUMES,
    secrets=SECRETS,
)
def run_small_model(
    model: str,
    task: str = "arithmetic",
    n_pairs: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute GlassChain for <=3B models on L4 / A10G GPUs."""
    return _execute_benchmark(model=model, task=task, n_pairs=n_pairs, seed=seed)


@app.function(
    image=image,
    gpu=DEFAULT_LARGE_GPU,
    timeout=5400,
    volumes=VOLUMES,
    secrets=SECRETS,
)
def run_large_model(
    model: str,
    task: str = "arithmetic",
    n_pairs: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute GlassChain for 7B models on A100-40GB / A100-80GB GPUs."""
    return _execute_benchmark(model=model, task=task, n_pairs=n_pairs, seed=seed)


def _save_local_result(result: dict[str, Any], out_root: Path) -> Path:
    """Write downloaded `manifest.json` and `dataset.jsonl` to the local filesystem."""
    target_dir = out_root / result["model"] / f"{result['task']}_n{result['n_pairs']}_s{result['seed']}"
    target_dir.mkdir(parents=True, exist_ok=True)

    manifest_file = target_dir / "manifest.json"
    manifest_file.write_text(result["manifest_json"], encoding="utf-8")

    if result["dataset_jsonl"]:
        dataset_file = target_dir / "dataset.jsonl"
        dataset_file.write_text(result["dataset_jsonl"], encoding="utf-8")

    return manifest_file


def _format_float(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.3f}"
    return "n/a"


@app.local_entrypoint()
def main(
    model: str = "qwen25-1.5b-instruct",
    task: str = "arithmetic",
    n_pairs: int = 500,
    seed: int = 42,
    out_dir: str = "results/modal",
    gpu: str = "",
    all_core: bool = False,
    all_tasks: bool = False,
) -> None:
    """Launch one or more GlassChain runs on Modal and download results locally."""
    tasks_to_run = list(SUPPORTED_TASKS) if all_tasks else [task]
    for t in tasks_to_run:
        if t not in SUPPORTED_TASKS:
            raise ValueError(f"Unsupported task {t!r}. Expected one of {SUPPORTED_TASKS}.")

    models_to_run = list(CORE_MODELS) if all_core else [model]
    jobs: list[tuple[str, str, int, int]] = [
        (m, t, n_pairs, seed) for m in models_to_run for t in tasks_to_run
    ]

    small_jobs = [job for job in jobs if not is_large_model(job[0])]
    large_jobs = [job for job in jobs if is_large_model(job[0])]

    small_fn = (
        run_small_model.with_options(gpu=gpu)
        if gpu and gpu in VALID_SMALL_GPUS
        else run_small_model
    )
    large_fn = (
        run_large_model.with_options(gpu=gpu)
        if gpu and gpu in VALID_LARGE_GPUS
        else run_large_model
    )
    if gpu and gpu not in (VALID_SMALL_GPUS | VALID_LARGE_GPUS):
        # Allow any explicit Modal GPU spec (e.g. "H100") as an override on both tiers.
        small_fn = run_small_model.with_options(gpu=gpu)
        large_fn = run_large_model.with_options(gpu=gpu)

    print(
        f"Dispatching {len(jobs)} GlassChain job(s) on Modal "
        f"({len(small_jobs)} small-tier, {len(large_jobs)} large-tier)..."
    )

    results: list[dict[str, Any]] = []
    if len(jobs) == 1:
        job = jobs[0]
        fn = large_fn if is_large_model(job[0]) else small_fn
        results.append(fn.remote(*job))
    else:
        # Execute small-tier and large-tier `.starmap()` streams concurrently so
        # all core models run in parallel across appropriate GPU types.
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = []
            if small_jobs:
                futures.append(pool.submit(lambda: list(small_fn.starmap(small_jobs))))
            if large_jobs:
                futures.append(pool.submit(lambda: list(large_fn.starmap(large_jobs))))
            for future in futures:
                results.extend(future.result())

    out_root = Path(out_dir)
    saved_manifests: list[Path] = []
    print("\n=== GlassChain Modal Run Summary ===")
    for res in results:
        manifest_path = _save_local_result(res, out_root)
        saved_manifests.append(manifest_path)
        s = res["summary"]
        print(
            f"- {res['model']} [{res['task']}]: "
            f"n_valid={s.get('n_valid')} | "
            f"unfaithful={_format_float(s.get('unfaithful_rate'))} | "
            f"circuit_auc={_format_float(s.get('circuit_auc'))} | "
            f"flip_rate={_format_float(s.get('best_flip_rate'))} | "
            f"saved={manifest_path}"
        )

    manifest_args = " ".join(str(p) for p in saved_manifests)
    print("\nNext steps:")
    print(f"  1. Compare & update web index:\n     glasschain compare {manifest_args} --output-index web/public/data/benchmark_index.json")
    print("  2. Or drag-and-drop any manifest.json into https://ashioyajotham.github.io/cot-faithfulness-mech-interp/")
