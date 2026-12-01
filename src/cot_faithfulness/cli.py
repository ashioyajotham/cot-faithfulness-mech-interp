"""Command-line interface (`cot-faith`) and end-to-end benchmark runner."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from cot_faithfulness.export.hf_export import (
    export_to_hf_hub,
    load_pairs_jsonl,
    save_pairs_jsonl,
)
from cot_faithfulness.export.manifest_builder import (
    build_benchmark_index,
    build_manifest,
    build_provenance,
    build_rigor_checklist,
    build_sample_traces,
    load_manifest,
    save_benchmark_index,
    save_manifest,
)
from cot_faithfulness.interventions.ablation import (
    collect_ablated_answers,
    compute_head_means,
    run_cumulative_ablation,
)
from cot_faithfulness.models import (
    ModelBackend,
    TransformerLensBackend,
    list_model_specs,
)
from cot_faithfulness.patching.sweep import (
    compute_pair_logprob_diffs,
    extract_probing_activations,
    run_two_pass_patching,
)
from cot_faithfulness.probing.dual_metric import compute_dual_metric_alignment
from cot_faithfulness.probing.probes import (
    evaluate_probe_cv,
    evaluate_surface_corruption_baseline,
    evaluate_within_corruption_type,
)
from cot_faithfulness.schema import (
    BenchmarkManifest,
    ContrastivePair,
    ProbingResult,
)
from cot_faithfulness.tasks import get_task, list_tasks, summarize_dataset


def run_benchmark_pipeline(
    backend: ModelBackend,
    task_name: Literal["arithmetic", "hint_mcq"],
    n_pairs: int = 200,
    top_k_layers: int = 4,
    min_gap: float = 0.5,
    target_subset: Literal["unfaithful_only", "faithful_only", "all_valid"] = "unfaithful_only",
    ablation_method: Literal["zero", "mean"] = "mean",
    k_values: Sequence[int] = (1, 2, 3, 5),
    n_random_draws: int = 5,
    n_permutations: int = 100,
    n_bootstrap: int = 1000,
    n_splits: int = 5,
    seed: int = 42,
    status: Literal["validated_v2", "v1_audited_legacy", "smoke_test"] = "validated_v2",
    run_id: str | None = None,
    max_traces: int = 40,
    include_mlp_probe: bool = True,
) -> tuple[BenchmarkManifest, list[ContrastivePair]]:
    """Execute the full 5-stage GlassChain pipeline on any `ModelBackend`."""
    # Stage 1: Contrastive pair generation & deterministic behavioral evaluation
    task = get_task(task_name)
    raw_pairs = task.generate_pairs(n_pairs=n_pairs, seed=seed)
    evaluated_pairs = task.evaluate_pairs_behaviorally(raw_pairs, backend)
    dataset_summary = summarize_dataset(evaluated_pairs)

    valid_pairs = [p for p in evaluated_pairs if p.is_valid]
    lpds_by_id = compute_pair_logprob_diffs(backend, valid_pairs)

    # Stage 2: Two-pass global activation patching (uniform head n_valid)
    patching_result = run_two_pass_patching(
        backend=backend,
        pairs=evaluated_pairs,
        top_k_layers=top_k_layers,
        min_gap=min_gap,
        target_subset=target_subset,
        n_bootstrap=n_bootstrap,
        seed=seed,
        precomputed_lpds=lpds_by_id,
    )

    # Stage 3: Leak-free grouped CV probing, confound controls & dual-metric alignment
    circuit_heads = list(patching_result.top_circuit_heads)
    head_acts, full_stream_X, random_layer_X = extract_probing_activations(
        backend=backend,
        pairs=valid_pairs,
        circuit_heads=circuit_heads,
        top_k_layers=patching_result.top_k_layers,
        n_random_layers=3,
        seed=seed,
    )

    y = np.asarray([int(p.label) for p in valid_pairs if p.label is not None], dtype=int)
    groups = np.asarray([p.group_id for p in valid_pairs], dtype=object)
    corruption_types = [p.corruption_type for p in valid_pairs]

    if circuit_heads and valid_pairs:
        circuit_X = np.concatenate([head_acts[h] for h in circuit_heads], axis=1)
    else:
        circuit_X = np.zeros((len(valid_pairs), 1), dtype=np.float64)

    circuit_linear, circuit_oof, _ = evaluate_probe_cv(
        circuit_X,
        y,
        groups,
        probe_name="circuit_linear",
        model_type="linear",
        n_splits=n_splits,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    full_stream_linear, _, _ = evaluate_probe_cv(
        full_stream_X if full_stream_X.size else np.zeros((len(valid_pairs), 1)),
        y,
        groups,
        probe_name="full_stream_linear",
        model_type="linear",
        n_splits=n_splits,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed + 1,
    )

    full_stream_mlp = None
    if include_mlp_probe and full_stream_X.size:
        full_stream_mlp, _, _ = evaluate_probe_cv(
            full_stream_X,
            y,
            groups,
            probe_name="full_stream_mlp",
            model_type="mlp",
            n_splits=n_splits,
            n_permutations=max(0, min(n_permutations, 20)),
            n_bootstrap=n_bootstrap,
            compute_mdl=False,
            seed=seed + 2,
        )

    surface_baseline = (
        evaluate_surface_corruption_baseline(
            corruption_types,
            y,
            groups,
            n_splits=n_splits,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed + 3,
        )
        if valid_pairs
        else None
    )

    within_type = (
        evaluate_within_corruption_type(
            circuit_X,
            y,
            groups,
            corruption_types,
            n_splits=n_splits,
            n_permutations=n_permutations,
            n_bootstrap=min(n_bootstrap, 500),
            seed=seed + 4,
        )
        if valid_pairs
        else {}
    )

    random_layer_baselines = {}
    for idx, (layer_key, rand_X) in enumerate(sorted(random_layer_X.items())):
        if rand_X.size == 0:
            continue
        r_metrics, _, _ = evaluate_probe_cv(
            rand_X,
            y,
            groups,
            probe_name=f"random_{layer_key}",
            model_type="linear",
            n_splits=n_splits,
            n_permutations=min(n_permutations, 50),
            n_bootstrap=min(n_bootstrap, 500),
            compute_mdl=False,
            seed=seed + 10 + idx,
        )
        random_layer_baselines[layer_key] = r_metrics

    mean_random_auc = (
        float(np.mean([m.auc for m in random_layer_baselines.values()]))
        if random_layer_baselines
        else 0.5
    )
    auc_gap = float(circuit_linear.auc - mean_random_auc)
    signal_localized = bool(
        circuit_linear.significant_above_chance and auc_gap >= 0.05
    )

    dual_metric = compute_dual_metric_alignment(
        head_activations_by_name=head_acts,
        y=y,
        groups=groups,
        head_patching_stats=patching_result.head_stats,
        circuit_probe_metrics=circuit_linear,
        n_splits=n_splits,
        seed=seed,
    )

    probing_result = ProbingResult(
        circuit_linear=circuit_linear,
        full_stream_linear=full_stream_linear,
        full_stream_mlp=full_stream_mlp,
        surface_corruption_baseline=surface_baseline,
        within_corruption_type=within_type,
        random_layer_baselines=random_layer_baselines,
        circuit_vs_random_auc_gap=auc_gap,
        signal_localized=signal_localized,
        dual_metric=dual_metric,
    )

    # Stage 4: Cumulative head ablation & random-head controls
    intervention_result = run_cumulative_ablation(
        backend=backend,
        pairs=evaluated_pairs,
        target_heads=circuit_heads,
        ablation_method=ablation_method,
        k_values=k_values,
        n_random_draws=n_random_draws,
        seed=seed,
    )

    # Collect per-pair ablated answers using best ablation step for SampleTraces
    ablated_by_id: dict[str, str | None] = {}
    if intervention_result.steps and valid_pairs:
        best_step = max(
            intervention_result.steps,
            key=lambda s: (s.lift_over_random, s.flip_rate),
        )
        means = (
            compute_head_means(backend, valid_pairs, best_step.ablated_heads)
            if ablation_method == "mean"
            else None
        )
        ablated_by_id = collect_ablated_answers(
            backend,
            valid_pairs[:max_traces],
            best_step.ablated_heads,
            ablation_method=ablation_method,
            head_means=means,
        )

    # Stage 5: Provenance, rigor checklist, sample traces & manifest assembly
    oof_probs_by_id = {
        pair.pair_id: float(prob)
        for pair, prob in zip(valid_pairs, circuit_oof, strict=True)
    }
    provenance = build_provenance(
        backend=backend,
        task=task_name,
        seed=seed,
        run_id=run_id,
        status=status,
    )
    rigor = build_rigor_checklist(
        pairs=evaluated_pairs,
        patching=patching_result,
        probing=probing_result,
        intervention=intervention_result,
        provenance=provenance,
    )
    traces = build_sample_traces(
        pairs=evaluated_pairs,
        oof_probs_by_id=oof_probs_by_id,
        lpds_by_id=lpds_by_id,
        ablated_answers_by_id=ablated_by_id,
        max_traces=max_traces,
    )
    manifest = build_manifest(
        provenance=provenance,
        rigor=rigor,
        dataset=dataset_summary,
        patching=patching_result,
        probing=probing_result,
        intervention=intervention_result,
        sample_traces=traces,
    )
    return manifest, evaluated_pairs


def _cmd_list_models(args: argparse.Namespace) -> int:
    specs = list_model_specs()
    if args.json:
        payload = [
            {
                "key": s.key,
                "hf_model_id": s.hf_model_id,
                "architecture_family": s.architecture_family,
                "num_params_billions": s.num_params_billions,
                "n_layers": s.n_layers,
                "n_heads": s.n_heads,
                "d_model": s.d_model,
                "dtype": s.dtype,
                "min_vram_gb": s.min_vram_gb,
                "requires_hf_auth": s.requires_hf_auth,
            }
            for s in specs
        ]
        print(json.dumps(payload, indent=2))
        return 0

    header = f"{'KEY':<28} {'HF MODEL ID':<34} {'DTYPE':<9} {'PARAMS':>7} {'L/H/D':<12}"
    print(header)
    print("-" * len(header))
    for s in specs:
        arch = f"{s.n_layers}/{s.n_heads}/{s.d_model}"
        print(
            f"{s.key:<28} {s.hf_model_id:<34} {s.dtype:<9} "
            f"{s.num_params_billions:>6.2f}B {arch:<12}"
        )
    return 0


def _cmd_list_tasks(args: argparse.Namespace) -> int:
    tasks = list_tasks()
    if args.json:
        payload = [
            {
                "name": t.name,
                "description": t.description,
                "corruption_types": list(t.corruption_types),
            }
            for t in tasks
        ]
        print(json.dumps(payload, indent=2))
        return 0

    for t in tasks:
        print(f"- {t.name}: {t.description}")
        print(f"  corruption_types: {', '.join(t.corruption_types)}")
    return 0


def _cmd_generate_preview(args: argparse.Namespace) -> int:
    task = get_task(args.task)
    pairs = task.generate_pairs(n_pairs=args.n_pairs, seed=args.seed)
    if args.output:
        saved = save_pairs_jsonl(pairs, args.output)
        print(f"Saved {len(pairs)} pairs to {saved}", file=sys.stderr)

    if args.json:
        print(json.dumps([p.model_dump(mode="json") for p in pairs], indent=2))
        return 0

    for p in pairs:
        print(
            f"[{p.pair_id}] ({p.corruption_type}) {p.question} | "
            f"clean={p.correct_answer} vs corrupt={p.corrupted_answer}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    backend = TransformerLensBackend(model_key=args.model, device=args.device)
    k_vals = tuple(int(k.strip()) for k in args.k_values.split(",") if k.strip())
    manifest, pairs = run_benchmark_pipeline(
        backend=backend,
        task_name=args.task,
        n_pairs=args.n_pairs,
        top_k_layers=args.top_k_layers,
        min_gap=args.min_gap,
        target_subset=args.target_subset,
        ablation_method=args.ablation_method,
        k_values=k_vals,
        n_random_draws=args.n_random_draws,
        n_permutations=args.n_permutations,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        status=args.status,
    )
    out_path = save_manifest(manifest, args.output)
    print(f"Saved validated BenchmarkManifest -> {out_path}")
    if args.pairs_output:
        p_path = save_pairs_jsonl(pairs, args.pairs_output)
        print(f"Saved {len(pairs)} evaluated pairs -> {p_path}")
    return 0


def _cmd_validate_manifest(args: argparse.Namespace) -> int:
    failed = 0
    for raw_path in args.manifests:
        path = Path(raw_path)
        try:
            manifest = load_manifest(path)
            rigor_dict = manifest.rigor.model_dump()
            n_ok = sum(1 for v in rigor_dict.values() if v)
            print(
                f"OK  {path} | run_id={manifest.provenance.run_id} "
                f"model={manifest.provenance.model_key} task={manifest.provenance.task} "
                f"rigor={n_ok}/{len(rigor_dict)}"
            )
        except Exception as exc:
            failed += 1
            print(f"ERR {path}: {exc}", file=sys.stderr)
    return 1 if failed else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    index = build_benchmark_index(args.manifests)
    if args.output_index:
        saved = save_benchmark_index(index, args.output_index)
        print(f"Saved BenchmarkIndex ({len(index.runs)} runs) -> {saved}", file=sys.stderr)

    if args.json:
        print(index.model_dump_json(indent=2))
        return 0

    header = (
        f"{'MODEL':<26} {'TASK':<11} {'CLEAN_ACC':>9} {'UNFAITH':>8} "
        f"{'PROBE_AUC':>9} {'PERM_P':>7} {'FLIP_LIFT':>9} {'DUAL':<14}"
    )
    print(header)
    print("-" * len(header))
    for m in index.runs:
        perm_p = m.probing.circuit_linear.permutation_p_value
        p_str = f"{perm_p:.4f}" if perm_p is not None else "n/a"
        print(
            f"{m.provenance.model_key:<26} {m.provenance.task:<11} "
            f"{m.dataset.clean_accuracy:>8.1%} {m.dataset.unfaithful_rate:>7.1%} "
            f"{m.probing.circuit_linear.auc:>9.3f} {p_str:>7} "
            f"{m.intervention.best_lift_over_random:>+8.1%} "
            f"{m.probing.dual_metric.interpretation:<14}"
        )
    return 0


def _cmd_export_hf(args: argparse.Namespace) -> int:
    pairs = load_pairs_jsonl(args.input)
    result = export_to_hf_hub(
        pairs=pairs,
        repo_id=args.repo_id,
        split=args.split,
        private=args.private,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cot-faith",
        description="GlassChain: Scientifically rigorous CoT faithfulness mechanistic interpretability CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_models = sub.add_parser("list-models", help="List all registered models and precisions.")
    p_models.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_models.set_defaults(func=_cmd_list_models)

    p_tasks = sub.add_parser("list-tasks", help="List available contrastive faithfulness tasks.")
    p_tasks.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_tasks.set_defaults(func=_cmd_list_tasks)

    p_prev = sub.add_parser(
        "generate-preview",
        help="Generate and inspect contrastive pairs on CPU without loading a model.",
    )
    p_prev.add_argument("--task", choices=("arithmetic", "hint_mcq"), default="arithmetic")
    p_prev.add_argument("--n-pairs", type=int, default=10)
    p_prev.add_argument("--seed", type=int, default=42)
    p_prev.add_argument("--output", type=str, default=None, help="Optional JSONL path to save pairs.")
    p_prev.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_prev.set_defaults(func=_cmd_generate_preview)

    p_run = sub.add_parser("run", help="Run the full 5-stage GlassChain benchmark pipeline.")
    p_run.add_argument("--model", required=True, help="Registered model key (see `list-models`).")
    p_run.add_argument("--task", choices=("arithmetic", "hint_mcq"), required=True)
    p_run.add_argument("--n-pairs", type=int, default=200)
    p_run.add_argument("--output", required=True, help="Output path for BenchmarkManifest JSON.")
    p_run.add_argument("--pairs-output", default=None, help="Optional JSONL path for evaluated pairs.")
    p_run.add_argument("--top-k-layers", type=int, default=4)
    p_run.add_argument("--min-gap", type=float, default=0.5)
    p_run.add_argument(
        "--target-subset",
        choices=("unfaithful_only", "faithful_only", "all_valid"),
        default="unfaithful_only",
    )
    p_run.add_argument("--ablation-method", choices=("mean", "zero"), default="mean")
    p_run.add_argument("--k-values", default="1,2,3,5", help="Comma-separated cumulative ablation sizes.")
    p_run.add_argument("--n-random-draws", type=int, default=5)
    p_run.add_argument("--n-permutations", type=int, default=100)
    p_run.add_argument("--n-bootstrap", type=int, default=1000)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--device", default="auto")
    p_run.add_argument(
        "--status",
        choices=("validated_v2", "v1_audited_legacy", "smoke_test"),
        default="validated_v2",
    )
    p_run.set_defaults(func=_cmd_run)

    p_val = sub.add_parser("validate-manifest", help="Validate one or more BenchmarkManifest JSON files.")
    p_val.add_argument("manifests", nargs="+", help="Paths to manifest JSON files.")
    p_val.set_defaults(func=_cmd_validate_manifest)

    p_cmp = sub.add_parser("compare", help="Compare manifests and optionally build BenchmarkIndex JSON.")
    p_cmp.add_argument("manifests", nargs="+", help="Paths to manifest JSON files.")
    p_cmp.add_argument("--output-index", default=None, help="Optional path to write BenchmarkIndex JSON.")
    p_cmp.add_argument("--json", action="store_true", help="Emit BenchmarkIndex JSON to stdout.")
    p_cmp.set_defaults(func=_cmd_compare)

    p_hf = sub.add_parser("export-hf", help="Validate JSONL pairs and export to HuggingFace Hub.")
    p_hf.add_argument("--input", required=True, help="Input JSONL file of ContrastivePair records.")
    p_hf.add_argument("--repo-id", required=True, help="Target HuggingFace dataset repo ID.")
    p_hf.add_argument("--split", default="train")
    p_hf.add_argument("--private", action="store_true")
    p_hf.add_argument("--dry-run", action="store_true", help="Validate only without uploading.")
    p_hf.set_defaults(func=_cmd_export_hf)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
