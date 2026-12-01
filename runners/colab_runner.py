"""Google Colab / single-GPU runner for GlassChain (`glasschain` / `cot-faith`).

Clean, zero-hack Python entrypoint suitable for Google Colab notebooks or any
single-GPU workstation. Automatically installs `glasschain[models]` if
missing, checks CUDA + bfloat16 capability, runs `glasschain run`, validates the
manifest with `glasschain validate-manifest`, and prints instructions to load
`manifest.json` into the GlassChain web explorer.

Example
-------
    python runners/colab_runner.py --model gemma2-2b-it --task arithmetic --n-pairs 500
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

EXPLORER_URL = "https://ashioyajotham.github.io/cot-faithfulness-mech-interp/"
SUPPORTED_TASKS: tuple[str, ...] = ("arithmetic", "hint_mcq")
GATED_MODELS: frozenset[str] = frozenset({"gemma2-2b-it", "llama32-3b-instruct"})
LARGE_MODELS: frozenset[str] = frozenset({"qwen25-7b-instruct", "qwen25-math-7b-instruct"})


def _is_colab() -> bool:
    return importlib.util.find_spec("google.colab") is not None


def _ensure_dependencies(repo_dir: Path, skip_install: bool) -> None:
    """Install `glasschain[models]` if required packages are missing."""
    required_modules = ("cot_faithfulness", "glasschain", "torch", "transformer_lens", "transformers")
    missing = [mod for mod in required_modules if importlib.util.find_spec(mod) is None]

    if not missing:
        print("[colab] All required packages are already installed.")
        return

    if skip_install:
        raise RuntimeError(
            f"Missing required packages: {', '.join(missing)}. "
            f"Re-run without --skip-install or run: pip install -e '{repo_dir}[models]'"
        )

    print(f"[colab] Missing packages ({', '.join(missing)}). Installing {repo_dir}[models]...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", f"{repo_dir}[models]"],
        check=True,
    )
    print("[colab] Installation complete.")


def _configure_hf_auth(model: str, explicit_token: str | None) -> None:
    """Configure HuggingFace authentication from CLI flag, env var, or Colab Secrets."""
    token = explicit_token or os.environ.get("HF_TOKEN")
    if not token and _is_colab():
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None

    if token:
        os.environ["HF_TOKEN"] = token
        try:
            from huggingface_hub import login

            login(token=token, add_to_git_credential=False)
            print("[colab] Authenticated with HuggingFace Hub.")
        except Exception as exc:
            print(f"[colab] Warning: HF_TOKEN set, but huggingface_hub.login() failed: {exc}")
    elif model in GATED_MODELS:
        print(
            f"[colab] Warning: '{model}' is a gated HuggingFace model and HF_TOKEN is not set.\n"
            "        In Colab, add HF_TOKEN under the key icon (Secrets) or pass --hf-token."
        )


def _check_gpu(model: str) -> dict[str, Any]:
    """Verify CUDA availability, VRAM, and bfloat16 support."""
    import torch

    if not torch.cuda.is_available():
        print(
            "[colab] WARNING: No CUDA GPU detected. Running on CPU will be very slow.\n"
            "        In Colab: Runtime -> Change runtime type -> Hardware accelerator -> GPU (L4 or A100)."
        )
        return {"cuda": False, "device": "cpu", "vram_gb": 0.0, "bf16": False}

    device_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    bf16_ok = bool(torch.cuda.is_bf16_supported())

    print(
        f"[colab] GPU detected: {device_name} | "
        f"VRAM: {vram_gb:.1f} GB | "
        f"CUDA: {torch.version.cuda} | "
        f"bf16 supported: {bf16_ok}"
    )

    if not bf16_ok:
        print(
            "[colab] Note: This GPU does not natively support bfloat16 (e.g., T4). "
            "Prefer an L4 or A100 runtime for Gemma 2 and 7B models."
        )
    if model in LARGE_MODELS and vram_gb < 22.0:
        print(
            f"[colab] WARNING: '{model}' typically requires >=24-40 GB VRAM "
            f"(detected {vram_gb:.1f} GB). Consider switching to an A100 runtime or using a <=3B model."
        )

    return {
        "cuda": True,
        "device": device_name,
        "vram_gb": round(vram_gb, 2),
        "bf16": bf16_ok,
    }


def _resolve_cli() -> list[str]:
    """Return the command prefix to invoke the `glasschain` CLI cleanly."""
    cli_bin = shutil.which("glasschain") or shutil.which("cot-faith")
    if cli_bin:
        return [cli_bin]
    return [sys.executable, "-m", "cot_faithfulness.cli"]


def _print_summary(manifest_path: Path) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov = data.get("provenance", {})
    ds = data.get("dataset", {})
    probe = data.get("probing", {}).get("circuit_linear", {})
    interv = data.get("intervention", {})

    def _fmt(val: Any) -> str:
        return f"{val:.3f}" if isinstance(val, (int, float)) else "n/a"

    print("\n=== GlassChain Run Complete ===")
    print(f"  Model:            {prov.get('model_key')} ({prov.get('hf_model_id')})")
    print(f"  Task:             {prov.get('task')}")
    print(f"  Valid pairs:      {ds.get('n_valid')} / {ds.get('n_generated')}")
    print(f"  Unfaithful rate:  {_fmt(ds.get('unfaithful_rate'))}")
    print(f"  Circuit Probe AUC:{_fmt(probe.get('auc'))}")
    print(f"  Best Flip Rate:   {_fmt(interv.get('best_flip_rate'))}")
    print(f"  Manifest path:    {manifest_path.resolve()}")
    print("\n=== Explore Your Results ===")
    print(f"  1. Download `{manifest_path.resolve()}` to your computer.")
    if _is_colab():
        print("     In a Colab cell, you can download it directly with:")
        print(f"       from google.colab import files; files.download('{manifest_path.resolve()}')")
    print(f"  2. Open GlassChain Explorer: {EXPLORER_URL}")
    print("  3. Drag and drop `manifest.json` onto the page to inspect heatmaps, probes,")
    print("     ablation curves, and pair-level traces interactively (100% client-side).")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a GlassChain benchmark on Google Colab or a local single GPU."
    )
    parser.add_argument(
        "--model",
        default="gemma2-2b-it",
        help="Model key or HuggingFace ID (default: gemma2-2b-it).",
    )
    parser.add_argument(
        "--task",
        choices=SUPPORTED_TASKS,
        default="arithmetic",
        help="Benchmark task to run (default: arithmetic).",
    )
    parser.add_argument(
        "--n-pairs",
        type=int,
        default=500,
        help="Number of contrastive pairs to generate and evaluate (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for manifest.json and dataset.jsonl (default: results/colab/<model>_<task>).",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the cot-faithfulness-mech-interp repository root.",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Optional HuggingFace token for gated models (or set HF_TOKEN env / Colab Secret).",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip automatic `pip install -e .[models]` check.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="When running inside Google Colab, trigger browser download of manifest.json upon completion.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out or (Path("results/colab") / f"{args.model}_{args.task}_n{args.n_pairs}_s{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    _ensure_dependencies(repo_dir=args.repo_dir, skip_install=args.skip_install)
    _configure_hf_auth(model=args.model, explicit_token=args.hf_token)
    _check_gpu(model=args.model)

    cli = _resolve_cli()
    run_cmd = [
        *cli,
        "run",
        "--model",
        args.model,
        "--task",
        args.task,
        "--n-pairs",
        str(args.n_pairs),
        "--seed",
        str(args.seed),
        "--out",
        str(out_dir),
    ]
    print(f"[colab] Executing: {' '.join(run_cmd)}")
    subprocess.run(run_cmd, check=True)

    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Expected manifest not found at {manifest_path}")

    validate_cmd = [*cli, "validate-manifest", str(manifest_path)]
    print(f"[colab] Validating: {' '.join(validate_cmd)}")
    subprocess.run(validate_cmd, check=True)

    _print_summary(manifest_path)

    if args.download and _is_colab():
        from google.colab import files  # type: ignore[import-not-found]

        files.download(str(manifest_path.resolve()))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
