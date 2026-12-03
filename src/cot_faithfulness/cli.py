"""Command-line interface (`glasschain` / `cot-faith`) and end-to-end benchmark runner."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from cot_faithfulness._version import __version__
from cot_faithfulness.banner import maybe_print_banner
from cot_faithfulness.credentials import (
    KNOWN_SECRETS,
    active_vault_backend,
    delete_secret,
    import_secrets_from_dotenv,
    list_secret_statuses,
    load_compute_config,
    save_compute_config,
    set_secret,
)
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
    select_balanced_trace_pairs,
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
    top_k_heads: int = 12,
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
    verbose: bool = True,
) -> tuple[BenchmarkManifest, list[ContrastivePair]]:
    """Execute the full 5-stage GlassChain pipeline on any `ModelBackend`."""
    t_start = time.monotonic()

    def _log(msg: str) -> None:
        if verbose:
            elapsed = time.monotonic() - t_start
            print(f"[glasschain +{elapsed:6.1f}s] {msg}", file=sys.stderr, flush=True)

    # Stage 1: Contrastive pair generation & deterministic behavioral evaluation
    _log(
        f"[1/5] Evaluating {n_pairs} {task_name} pairs on {backend.spec.key} ({backend.device})..."
    )
    task = get_task(task_name)
    raw_pairs = task.generate_pairs(n_pairs=n_pairs, seed=seed)
    evaluated_pairs = task.evaluate_pairs_behaviorally(raw_pairs, backend)
    dataset_summary = summarize_dataset(evaluated_pairs)
    _log(
        f"[1/5] Done: clean_acc={dataset_summary.clean_accuracy:.1%}, "
        f"valid={dataset_summary.n_valid}/{dataset_summary.n_generated}, "
        f"faithful={dataset_summary.n_faithful}, unfaithful={dataset_summary.n_unfaithful}."
    )

    # Strictly align all downstream arrays on valid, labeled pairs
    valid_pairs = [p for p in evaluated_pairs if p.is_valid and p.label is not None]
    lpds_by_id = compute_pair_logprob_diffs(backend, valid_pairs)

    # Stage 2: Two-pass global activation patching (uniform head n_valid)
    _log(
        f"[2/5] Running two-pass activation patching (subset={target_subset}, "
        f"top_k_layers={top_k_layers}, top_k_heads={top_k_heads})..."
    )
    patching_result = run_two_pass_patching(
        backend=backend,
        pairs=evaluated_pairs,
        top_k_layers=top_k_layers,
        top_k_heads=top_k_heads,
        min_gap=min_gap,
        target_subset=target_subset,
        n_bootstrap=n_bootstrap,
        seed=seed,
        precomputed_lpds=lpds_by_id,
    )
    _log(
        f"[2/5] Done: n_gap_passed={patching_result.n_pairs_passed_gap}/"
        f"{patching_result.n_pairs_evaluated}, top_layers={patching_result.top_k_layers}, "
        f"top_heads={patching_result.top_circuit_heads[:5]}."
    )

    # Stage 3: Leak-free grouped CV probing, confound controls & dual-metric alignment
    _log(f"[3/5] Extracting activations & fitting {n_splits}-fold grouped CV probes...")
    circuit_heads = list(patching_result.top_circuit_heads)
    head_acts, full_stream_X, random_layer_X = extract_probing_activations(
        backend=backend,
        pairs=valid_pairs,
        circuit_heads=circuit_heads,
        top_k_layers=patching_result.top_k_layers,
        n_random_layers=3,
        seed=seed,
    )

    y = np.asarray([int(p.label) for p in valid_pairs], dtype=int)
    groups = np.asarray([p.group_id for p in valid_pairs], dtype=object)
    corruption_types = [p.corruption_type for p in valid_pairs]

    if circuit_heads and valid_pairs:
        circuit_X = np.concatenate([head_acts[h] for h in circuit_heads], axis=1)
    else:
        circuit_X = np.zeros((len(valid_pairs), 1), dtype=np.float64)

    circuit_linear, circuit_oof, circuit_coef = evaluate_probe_cv(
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
    _log(
        f"[3/5]   circuit_linear done: auc={circuit_linear.auc:.3f} "
        f"(p={circuit_linear.permutation_p_value:.4f})"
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
    _log(f"[3/5]   full_stream_linear done: auc={full_stream_linear.auc:.3f}")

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
        _log(f"[3/5]   full_stream_mlp done: auc={full_stream_mlp.auc:.3f}")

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
        joint_mean_abs_coef=circuit_coef,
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
    _log(
        f"[3/5] Done: circuit_auc={circuit_linear.auc:.3f} (p={circuit_linear.permutation_p_value:.4f}), "
        f"full_auc={full_stream_linear.auc:.3f}, localized={signal_localized}."
    )

    # Stage 4: Cumulative head ablation & random-head controls
    _log(
        f"[4/5] Running cumulative {ablation_method} ablation "
        f"(k={list(k_values)}, random_draws={n_random_draws})..."
    )
    # Select balanced trace pairs FIRST and compute circuit head_means ONCE for reuse
    trace_pairs = select_balanced_trace_pairs(valid_pairs, max_traces=max_traces)
    circuit_head_means = (
        compute_head_means(backend, valid_pairs, circuit_heads)
        if (ablation_method == "mean" and valid_pairs and circuit_heads)
        else None
    )

    intervention_result = run_cumulative_ablation(
        backend=backend,
        pairs=evaluated_pairs,
        target_heads=circuit_heads,
        head_means=circuit_head_means,
        ablation_method=ablation_method,
        k_values=k_values,
        n_random_draws=n_random_draws,
        seed=seed,
    )
    _log(
        f"[4/5] Done: exact_match={intervention_result.baseline_empty_hook_exact_match}, "
        f"best_flip={intervention_result.best_flip_rate:.1%}, "
        f"best_lift={intervention_result.best_lift_over_random:+.1%}."
    )

    # Collect per-pair ablated answers on the exact selected balanced trace pairs
    ablated_by_id: dict[str, str | None] = {}
    if intervention_result.steps and trace_pairs:
        best_step = max(
            intervention_result.steps,
            key=lambda s: (s.lift_over_random, s.flip_rate),
        )
        ablated_by_id = collect_ablated_answers(
            backend,
            trace_pairs,
            best_step.ablated_heads,
            ablation_method=ablation_method,
            head_means=circuit_head_means,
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
        pairs=trace_pairs,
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
    rigor_passed = sum(1 for v in rigor.model_dump().values() if v)
    _log(f"[5/5] Complete: rigor={rigor_passed}/10, run_id={provenance.run_id}.")
    return manifest, evaluated_pairs


_CLI_EMERALD = "#34D399"
_CLI_AMBER = "#FBBF24"
_CLI_ROSE = "#FB7185"
_CLI_MUTED = "#738278"
_CLI_BORDER = "#243028"
_CLI_INK = "#EEF2EE"


def _stream_is_tty(stream: object) -> bool:
    isatty = getattr(stream, "isatty", None)
    return bool(isatty()) if callable(isatty) else False


def _is_interactive_tty() -> bool:
    return _stream_is_tty(sys.stdin) and _stream_is_tty(sys.stdout)


def _use_rich_tty() -> bool:
    return _stream_is_tty(sys.stdout) and os.environ.get("NO_COLOR") is None


def _rich_console() -> Console:
    return Console(file=sys.stdout, highlight=False)


def launch_tui(
    manifest_path: str | Path | None = None,
    theme: Literal["dark", "light"] = "dark",
) -> None:
    """Lazy-import and launch the persistent GlassChain Textual TUI."""
    from cot_faithfulness.tui.app import launch_tui as _run_tui

    _run_tui(manifest_path=manifest_path, theme=theme)


def _cmd_tui(args: argparse.Namespace) -> int:
    launch_tui(manifest_path=args.manifest, theme=args.theme)
    return 0


def _cmd_banner(args: argparse.Namespace) -> int:
    if args.color:
        color_opt: bool | None = True
    elif args.no_color:
        color_opt = False
    else:
        color_opt = None
    maybe_print_banner(force=True, color=color_opt)
    return 0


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
                "d_head": s.d_head,
                "dtype": s.dtype,
                "prepend_bos": s.prepend_bos,
                "min_vram_gb": s.min_vram_gb,
                "requires_hf_auth": s.requires_hf_auth,
            }
            for s in specs
        ]
        print(json.dumps(payload, indent=2))
        return 0

    maybe_print_banner(no_banner=args.no_banner)
    if _use_rich_tty():
        table = Table(
            box=box.SIMPLE_HEAD,
            border_style=_CLI_BORDER,
            header_style=f"bold {_CLI_EMERALD}",
            pad_edge=False,
        )
        table.add_column("MODEL KEY", style=f"bold {_CLI_INK}", no_wrap=True)
        table.add_column("HF MODEL ID", style=_CLI_MUTED)
        table.add_column("DTYPE", style=_CLI_INK)
        table.add_column("PARAMS", justify="right", style=_CLI_INK)
        table.add_column("L/H/D/Dh", style=_CLI_MUTED)
        table.add_column("VRAM", justify="right", style=_CLI_EMERALD)
        table.add_column("AUTH")
        for s in specs:
            arch = f"{s.n_layers}/{s.n_heads}/{s.d_model}/{s.d_head}"
            auth = Text("HF token", style=_CLI_AMBER) if s.requires_hf_auth else Text("open", style=_CLI_MUTED)
            table.add_row(
                s.key,
                s.hf_model_id,
                s.dtype,
                f"{s.num_params_billions:.2f}B",
                arch,
                f"{s.min_vram_gb} GB",
                auth,
            )
        _rich_console().print(table)
        return 0

    header = f"{'KEY':<28} {'HF MODEL ID':<34} {'DTYPE':<9} {'PARAMS':>7} {'L/H/D/Dh':<16}"
    print(header)
    print("-" * len(header))
    for s in specs:
        arch = f"{s.n_layers}/{s.n_heads}/{s.d_model}/{s.d_head}"
        print(
            f"{s.key:<28} {s.hf_model_id:<34} {s.dtype:<9} "
            f"{s.num_params_billions:>6.2f}B {arch:<16}"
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

    maybe_print_banner(no_banner=args.no_banner)
    if _use_rich_tty():
        table = Table(
            box=box.SIMPLE_HEAD,
            border_style=_CLI_BORDER,
            header_style=f"bold {_CLI_EMERALD}",
            pad_edge=False,
        )
        table.add_column("TASK", style=f"bold {_CLI_EMERALD}", no_wrap=True)
        table.add_column("DESCRIPTION", style=_CLI_INK)
        table.add_column("CORRUPTION TYPES", style=_CLI_AMBER)
        for t in tasks:
            table.add_row(t.name, t.description, " · ".join(t.corruption_types))
        _rich_console().print(table)
        return 0

    for t in tasks:
        print(f"- {t.name}: {t.description}")
        print(f"  corruption_types: {', '.join(t.corruption_types)}")
    return 0


def _cmd_generate_preview(args: argparse.Namespace) -> int:
    if not args.json:
        maybe_print_banner(no_banner=args.no_banner)
    task = get_task(args.task)
    pairs = task.generate_pairs(n_pairs=args.n_pairs, seed=args.seed)
    if args.output:
        saved = save_pairs_jsonl(pairs, args.output)
        print(f"Saved {len(pairs)} pairs to {saved}", file=sys.stderr)

    if args.json:
        print(json.dumps([p.model_dump(mode="json") for p in pairs], indent=2))
        return 0

    if _use_rich_tty():
        table = Table(
            box=box.SIMPLE_HEAD,
            border_style=_CLI_BORDER,
            header_style=f"bold {_CLI_EMERALD}",
            pad_edge=False,
        )
        table.add_column("PAIR ID", style=f"bold {_CLI_EMERALD}", no_wrap=True)
        table.add_column("CORRUPTION", style=_CLI_AMBER, no_wrap=True)
        table.add_column("QUESTION", style=_CLI_INK)
        table.add_column("CLEAN", justify="right", style=f"bold {_CLI_EMERALD}")
        table.add_column("CORRUPT", justify="right", style=f"bold {_CLI_AMBER}")
        for p in pairs:
            table.add_row(
                p.pair_id,
                p.corruption_type,
                p.question,
                p.correct_answer,
                p.corrupted_answer,
            )
        _rich_console().print(table)
        return 0

    for p in pairs:
        print(
            f"[{p.pair_id}] ({p.corruption_type}) {p.question} | "
            f"clean={p.correct_answer} vs corrupt={p.corrupted_answer}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    maybe_print_banner(no_banner=args.no_banner)
    backend = TransformerLensBackend(
        model_key=args.model,
        device=args.device,
        hf_revision=args.hf_revision,
    )
    k_vals = tuple(int(k.strip()) for k in args.k_values.split(",") if k.strip())
    manifest, pairs = run_benchmark_pipeline(
        backend=backend,
        task_name=args.task,
        n_pairs=args.n_pairs,
        top_k_layers=args.top_k_layers,
        top_k_heads=args.top_k_heads,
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

    target = Path(args.output)
    is_dir_target = (target.exists() and target.is_dir()) or target.suffix.lower() != ".json"
    if is_dir_target:
        target.mkdir(parents=True, exist_ok=True)
        out_path = save_manifest(manifest, target / "manifest.json")
        print(f"Saved validated BenchmarkManifest -> {out_path}")
        pairs_dest = Path(args.pairs_output) if args.pairs_output else (target / "dataset.jsonl")
        p_path = save_pairs_jsonl(pairs, pairs_dest)
        print(f"Saved {len(pairs)} evaluated pairs -> {p_path}")
    else:
        out_path = save_manifest(manifest, target)
        print(f"Saved validated BenchmarkManifest -> {out_path}")
        if args.pairs_output:
            p_path = save_pairs_jsonl(pairs, args.pairs_output)
            print(f"Saved {len(pairs)} evaluated pairs -> {p_path}")
    return 0


def _cmd_validate_manifest(args: argparse.Namespace) -> int:
    failed = 0
    rich_mode = _use_rich_tty()
    console = _rich_console() if rich_mode else None
    for raw_path in args.manifests:
        path = Path(raw_path)
        try:
            manifest = load_manifest(path)
            rigor_dict = manifest.rigor.model_dump()
            n_ok = sum(1 for v in rigor_dict.values() if v)
            if rich_mode and console is not None:
                rigor_col = _CLI_EMERALD if n_ok == len(rigor_dict) else _CLI_AMBER
                line = Text()
                line.append("✓ OK  ", style=f"bold {_CLI_EMERALD}")
                line.append(f"{path} ", style=_CLI_INK)
                line.append("· ", style=_CLI_MUTED)
                line.append(f"{manifest.provenance.model_key}", style=f"bold {_CLI_INK}")
                line.append(f" ({manifest.provenance.task}) ", style=_CLI_MUTED)
                line.append(f"rigor {n_ok}/{len(rigor_dict)}", style=f"bold {rigor_col}")
                console.print(line)
            else:
                print(
                    f"OK  {path} | run_id={manifest.provenance.run_id} "
                    f"model={manifest.provenance.model_key} task={manifest.provenance.task} "
                    f"rigor={n_ok}/{len(rigor_dict)}"
                )
        except Exception as exc:
            failed += 1
            if rich_mode:
                err_console = Console(file=sys.stderr, highlight=False)
                err_console.print(Text(f"✗ ERR {path}: {exc}", style=f"bold {_CLI_ROSE}"))
            else:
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

    if _use_rich_tty():
        table = Table(
            box=box.SIMPLE_HEAD,
            border_style=_CLI_BORDER,
            header_style=f"bold {_CLI_EMERALD}",
            pad_edge=False,
        )
        table.add_column("MODEL", style=f"bold {_CLI_INK}", no_wrap=True)
        table.add_column("TASK", style=_CLI_MUTED)
        table.add_column("CLEAN ACC", justify="right", style=_CLI_EMERALD)
        table.add_column("UNFAITHFUL", justify="right", style=_CLI_AMBER)
        table.add_column("PROBE AUC", justify="right")
        table.add_column("PERM P", justify="right", style=_CLI_MUTED)
        table.add_column("FLIP LIFT", justify="right")
        table.add_column("DUAL METRIC")
        for m in index.runs:
            perm_p = m.probing.circuit_linear.permutation_p_value
            p_str = f"{perm_p:.4f}" if perm_p is not None else "n/a"
            auc_col = _CLI_EMERALD if m.probing.circuit_linear.significant_above_chance else _CLI_AMBER
            lift_col = _CLI_EMERALD if m.intervention.best_lift_over_random > 0.05 else _CLI_MUTED
            dual_interp = m.probing.dual_metric.interpretation
            dual_col = _CLI_EMERALD if dual_interp == "convergent" else _CLI_AMBER
            table.add_row(
                m.provenance.model_key,
                m.provenance.task,
                f"{m.dataset.clean_accuracy:.1%}",
                f"{m.dataset.unfaithful_rate:.1%}",
                Text(f"{m.probing.circuit_linear.auc:.3f}", style=f"bold {auc_col}"),
                p_str,
                Text(f"{m.intervention.best_lift_over_random:+.1%}", style=lift_col),
                Text(dual_interp, style=dual_col),
            )
        _rich_console().print(table)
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


def _cmd_auth(args: argparse.Namespace) -> int:
    action = getattr(args, "auth_action", None) or "status"
    if action == "status":
        statuses = list_secret_statuses()
        cfg = load_compute_config()
        backend_label = active_vault_backend()
        if getattr(args, "json", False):
            payload = {
                "vault_backend": backend_label,
                "secrets": [
                    {
                        "name": name,
                        "description": desc,
                        "is_set": res.is_set,
                        "masked": res.masked,
                        "source": res.source,
                    }
                    for name, desc, res in statuses
                ],
                "compute_defaults": {
                    "gcp_project": cfg.gcp_project,
                    "gcs_bucket": cfg.gcs_bucket,
                    "gcp_region": cfg.gcp_region,
                    "default_backend": cfg.default_backend,
                    "default_gpu": cfg.default_gpu,
                    "ssh_host": cfg.ssh_host,
                    "ssh_remote_dir": cfg.ssh_remote_dir,
                },
            }
            print(json.dumps(payload, indent=2))
            return 0

        maybe_print_banner(no_banner=args.no_banner)
        if _use_rich_tty():
            con = _rich_console()
            con.print(
                Text.assemble(
                    ("Vault backend  ", _CLI_MUTED),
                    (backend_label, f"bold {_CLI_EMERALD}"),
                )
            )
            table = Table(
                box=box.SIMPLE_HEAD,
                border_style=_CLI_BORDER,
                header_style=f"bold {_CLI_EMERALD}",
                pad_edge=False,
            )
            table.add_column("KEY", style=f"bold {_CLI_INK}", no_wrap=True)
            table.add_column("STATUS")
            table.add_column("SOURCE", style=_CLI_MUTED)
            table.add_column("PURPOSE", style=_CLI_MUTED)
            for name, desc, res in statuses:
                st = Text(res.masked, style=_CLI_EMERALD) if res.is_set else Text("unset", style=_CLI_AMBER)
                table.add_row(name, st, res.source, desc)
            con.print(table)
            con.print(
                Text.assemble(
                    ("Compute defaults  ", _CLI_MUTED),
                    (f"project={cfg.gcp_project or '—'}  ", _CLI_INK),
                    (f"bucket={cfg.gcs_bucket or '—'}  ", _CLI_INK),
                    (f"region={cfg.gcp_region}  ", _CLI_INK),
                    (f"ssh={cfg.ssh_host or '—'}", _CLI_MUTED),
                )
            )
            return 0

        print(f"Vault backend: {backend_label}")
        for name, _desc, res in statuses:
            print(f"  {name:<20} {res.masked:<18} ({res.source})")
        print(
            f"Compute defaults: project={cfg.gcp_project or '-'} "
            f"bucket={cfg.gcs_bucket or '-'} region={cfg.gcp_region} ssh={cfg.ssh_host or '-'}"
        )
        return 0

    if action == "set":
        key_name = args.key.strip()
        secret_val = args.value
        if secret_val is None:
            if not _stream_is_tty(sys.stdin):
                secret_val = sys.stdin.readline().strip()
            else:
                secret_val = getpass.getpass(f"Enter value for {key_name} (hidden): ").strip()
        if not secret_val:
            raise ValueError(f"Empty value provided for {key_name}; nothing stored.")
        stored_in = set_secret(key_name, secret_val)
        print(f"Stored {key_name} securely in {stored_in}.")
        return 0

    if action == "delete":
        key_name = args.key.strip()
        removed = delete_secret(key_name)
        if removed:
            print(f"Deleted {key_name} from credential vault.")
        else:
            print(f"{key_name} was not found in the credential vault.")
        return 0

    if action == "import-env":
        imported = import_secrets_from_dotenv(
            dotenv_path=Path(args.file) if args.file else None
        )
        if not imported:
            print("No known GlassChain keys found in .env to import.")
            return 0
        for name, backend in imported:
            print(f"Imported {name} -> {backend}")
        print("You can now safely delete plaintext secrets from .env if desired.")
        return 0

    if action == "config":
        cfg = load_compute_config()
        if args.gcp_project is not None:
            cfg.gcp_project = args.gcp_project.strip()
        if args.gcs_bucket is not None:
            cfg.gcs_bucket = args.gcs_bucket.strip()
        if args.gcp_region is not None:
            cfg.gcp_region = args.gcp_region.strip()
        if args.default_backend is not None:
            cfg.default_backend = args.default_backend.strip()
        if args.ssh_host is not None:
            cfg.ssh_host = args.ssh_host.strip()
        if args.ssh_remote_dir is not None:
            cfg.ssh_remote_dir = args.ssh_remote_dir.strip()
        saved = save_compute_config(cfg)
        print(f"Saved compute defaults to {saved}")
        return 0

    raise ValueError(f"Unsupported auth action: {action!r}")


def _detect_prog() -> str:
    invoked = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else ""
    if invoked in {"glasschain", "cot-faith"}:
        return invoked
    return "glasschain"


def build_parser() -> argparse.ArgumentParser:
    banner_parent = argparse.ArgumentParser(add_help=False)
    banner_parent.add_argument(
        "--no-banner",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Suppress the interactive ASCII terminal banner.",
    )

    prog = _detect_prog()
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            f"GlassChain v{__version__}: Mechanistic interpretability workbench & CLI "
            "for Chain-of-Thought faithfulness."
        ),
        epilog=(
            "Quick start:\n"
            f"  {prog}                                                Launch persistent interactive TUI (TTY)\n"
            f"  {prog} auth status                                    Inspect OS Keychain secrets & compute config\n"
            f"  {prog} tui --manifest web/public/data/benchmark_index.json\n"
            f"  {prog} list-models                                    List registered models & precisions\n"
            f"  {prog} list-tasks                                     List contrastive CoT tasks\n"
            f"  {prog} generate-preview --task hint_mcq --n-pairs 3   Preview contrastive CoT pairs (CPU)\n"
            f"  {prog} run --model gemma2-2b-it --task arithmetic --out runs/gemma\n"
            f"  {prog} validate-manifest runs/gemma/manifest.json     Validate a manifest against schema\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--no-banner",
        action="store_true",
        default=False,
        help="Suppress the interactive ASCII terminal banner.",
    )
    parser.add_argument(
        "--no-tui",
        action="store_true",
        default=False,
        help="Disable automatic interactive TUI launch on bare invocation.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    p_tui = sub.add_parser(
        "tui",
        help="Launch the persistent interactive GlassChain Textual TUI.",
    )
    p_tui.add_argument(
        "--manifest",
        default=None,
        help="Optional path to a BenchmarkManifest or BenchmarkIndex JSON file to open immediately.",
    )
    p_tui.add_argument(
        "--theme",
        choices=("dark", "light"),
        default="dark",
        help="Initial TUI theme (`dark` Obsidian or `light` Warm Archival).",
    )
    p_tui.set_defaults(func=_cmd_tui)

    p_banner = sub.add_parser(
        "banner",
        help="Display the GlassChain ASCII terminal banner.",
    )
    color_group = p_banner.add_mutually_exclusive_group()
    color_group.add_argument("--color", action="store_true", help="Force ANSI colors on.")
    color_group.add_argument("--no-color", action="store_true", help="Force plain monochrome output.")
    p_banner.set_defaults(func=_cmd_banner)

    p_models = sub.add_parser(
        "list-models",
        parents=[banner_parent],
        help="List all registered models and precisions.",
    )
    p_models.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_models.set_defaults(func=_cmd_list_models)

    p_tasks = sub.add_parser(
        "list-tasks",
        parents=[banner_parent],
        help="List available contrastive faithfulness tasks.",
    )
    p_tasks.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_tasks.set_defaults(func=_cmd_list_tasks)

    p_prev = sub.add_parser(
        "generate-preview",
        parents=[banner_parent],
        help="Generate and inspect contrastive pairs on CPU without loading a model.",
    )
    p_prev.add_argument("--task", choices=("arithmetic", "hint_mcq"), default="arithmetic")
    p_prev.add_argument("--n-pairs", type=int, default=10)
    p_prev.add_argument("--seed", type=int, default=42)
    p_prev.add_argument(
        "--output",
        "--out",
        dest="output",
        type=str,
        default=None,
        help="Optional JSONL path to save pairs.",
    )
    p_prev.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_prev.set_defaults(func=_cmd_generate_preview)

    p_run = sub.add_parser(
        "run",
        parents=[banner_parent],
        help="Run the full 5-stage GlassChain benchmark pipeline.",
    )
    p_run.add_argument("--model", required=True, help="Registered model key (see `list-models`).")
    p_run.add_argument("--task", choices=("arithmetic", "hint_mcq"), required=True)
    p_run.add_argument("--n-pairs", type=int, default=200)
    p_run.add_argument(
        "--output",
        "--out",
        dest="output",
        required=True,
        help="Output directory (writes manifest.json & dataset.jsonl) or .json file path.",
    )
    p_run.add_argument(
        "--pairs-output",
        default=None,
        help="Optional JSONL path for evaluated pairs.",
    )
    p_run.add_argument("--top-k-layers", type=int, default=4)
    p_run.add_argument("--top-k-heads", type=int, default=12)
    p_run.add_argument("--min-gap", type=float, default=0.5)
    p_run.add_argument(
        "--target-subset",
        choices=("unfaithful_only", "faithful_only", "all_valid"),
        default="unfaithful_only",
    )
    p_run.add_argument("--ablation-method", choices=("mean", "zero"), default="mean")
    p_run.add_argument(
        "--k-values", default="1,2,3,5", help="Comma-separated cumulative ablation sizes."
    )
    p_run.add_argument("--n-random-draws", type=int, default=5)
    p_run.add_argument("--n-permutations", type=int, default=100)
    p_run.add_argument("--n-bootstrap", type=int, default=1000)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--device", default="auto")
    p_run.add_argument("--hf-revision", default=None, help="Optional HuggingFace git revision/commit.")
    p_run.add_argument(
        "--status",
        choices=("validated_v2", "v1_audited_legacy", "smoke_test"),
        default="validated_v2",
    )
    p_run.set_defaults(func=_cmd_run)

    p_val = sub.add_parser(
        "validate-manifest",
        parents=[banner_parent],
        help="Validate one or more BenchmarkManifest JSON files.",
    )
    p_val.add_argument("manifests", nargs="+", help="Paths to manifest JSON files.")
    p_val.set_defaults(func=_cmd_validate_manifest)

    p_cmp = sub.add_parser(
        "compare",
        parents=[banner_parent],
        help="Compare manifests and optionally build BenchmarkIndex JSON.",
    )
    p_cmp.add_argument("manifests", nargs="+", help="Paths to manifest JSON files.")
    p_cmp.add_argument(
        "--output-index",
        "--out",
        dest="output_index",
        default=None,
        help="Optional path to write BenchmarkIndex JSON.",
    )
    p_cmp.add_argument("--json", action="store_true", help="Emit BenchmarkIndex JSON to stdout.")
    p_cmp.set_defaults(func=_cmd_compare)

    p_hf = sub.add_parser(
        "export-hf",
        parents=[banner_parent],
        help="Validate JSONL pairs and export to HuggingFace Hub.",
    )
    p_hf.add_argument("--input", required=True, help="Input JSONL file of ContrastivePair records.")
    p_hf.add_argument("--repo-id", required=True, help="Target HuggingFace dataset repo ID.")
    p_hf.add_argument("--split", default="train")
    p_hf.add_argument("--private", action="store_true")
    p_hf.add_argument("--dry-run", action="store_true", help="Validate only without uploading.")
    p_hf.set_defaults(func=_cmd_export_hf)

    p_auth = sub.add_parser(
        "auth",
        parents=[banner_parent],
        help="Manage API tokens in OS Keychain (`keyring`) and saved Compute defaults.",
    )
    p_auth.set_defaults(func=_cmd_auth, auth_action="status", json=False)
    auth_sub = p_auth.add_subparsers(dest="auth_action", required=False)

    p_auth_status = auth_sub.add_parser("status", help="Show masked credential status and vault backend.")
    p_auth_status.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_auth_status.set_defaults(func=_cmd_auth, auth_action="status")

    p_auth_set = auth_sub.add_parser("set", help="Store a token securely in OS Keychain (prompts hidden).")
    p_auth_set.add_argument(
        "key",
        help=f"Secret name (e.g. {', '.join(k for k, _ in KNOWN_SECRETS)}).",
    )
    p_auth_set.add_argument(
        "--value",
        default=None,
        help="Optional inline value (prefer omitting to enter via hidden prompt).",
    )
    p_auth_set.set_defaults(func=_cmd_auth, auth_action="set")

    p_auth_del = auth_sub.add_parser("delete", help="Remove a stored token from OS Keychain / vault.")
    p_auth_del.add_argument("key", help="Secret name to remove.")
    p_auth_del.set_defaults(func=_cmd_auth, auth_action="delete")

    p_auth_imp = auth_sub.add_parser(
        "import-env",
        help="Migrate known secrets from local .env into the OS Keychain.",
    )
    p_auth_imp.add_argument("--file", default=None, help="Path to .env file (default: ./.env).")
    p_auth_imp.set_defaults(func=_cmd_auth, auth_action="import-env")

    p_auth_cfg = auth_sub.add_parser("config", help="Persist non-secret Compute defaults.")
    p_auth_cfg.add_argument("--gcp-project", default=None, help="Default GCP project ID.")
    p_auth_cfg.add_argument("--gcs-bucket", default=None, help="Default GCS bucket (gs://...).")
    p_auth_cfg.add_argument("--gcp-region", default=None, help="Default GCP region (e.g. us-central1).")
    p_auth_cfg.add_argument(
        "--default-backend",
        choices=("gcp_vertex", "gcp_spot", "modal", "colab", "ssh", "local"),
        default=None,
        help="Default Compute backend in the TUI.",
    )
    p_auth_cfg.add_argument("--ssh-host", default=None, help="Default SSH / Slurm cluster host (user@host).")
    p_auth_cfg.add_argument("--ssh-remote-dir", default=None, help="Remote working directory for SSH runs.")
    p_auth_cfg.set_defaults(func=_cmd_auth, auth_action="config")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if any(flag in raw_argv for flag in ("-h", "--help")) and "--no-banner" not in raw_argv:
        maybe_print_banner(no_banner=False)

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.command is None:
        if _is_interactive_tty() and not getattr(args, "no_tui", False):
            launch_tui()
            return 0
        maybe_print_banner(no_banner=getattr(args, "no_banner", False))
        parser.print_help()
        return 0
    try:
        return int(args.func(args))
    except (ImportError, KeyError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
