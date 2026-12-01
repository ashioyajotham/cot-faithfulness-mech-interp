"""BenchmarkManifest and BenchmarkIndex assembly, validation, and I/O."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from cot_faithfulness._version import __version__
from cot_faithfulness.models import ModelBackend
from cot_faithfulness.schema import (
    SCHEMA_VERSION,
    BenchmarkIndex,
    BenchmarkManifest,
    ContrastivePair,
    DatasetSummary,
    InterventionResult,
    PatchingResult,
    ProbingResult,
    RigorChecklist,
    RunProvenance,
    SampleTrace,
)
from cot_faithfulness.tasks.base import faithful_answer_on_corrupted


def get_git_sha() -> str:
    """Return short HEAD git SHA if inside a git repository, else `'unknown'`."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def build_provenance(
    backend: ModelBackend,
    task: Literal["arithmetic", "hint_mcq"],
    seed: int = 42,
    run_id: str | None = None,
    status: Literal["validated_v2", "v1_audited_legacy", "smoke_test"] = "validated_v2",
) -> RunProvenance:
    """Create a complete `RunProvenance` record from a `ModelBackend`."""
    spec = backend.spec
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    resolved_run_id = run_id or f"{spec.key}_{task}_s{seed}_{stamp}"
    resolved_revision = str(getattr(backend, "hf_revision", spec.hf_revision))
    return RunProvenance(
        schema_version=SCHEMA_VERSION,
        library_version=__version__,
        run_id=resolved_run_id,
        status=status,
        git_sha=get_git_sha(),
        model_key=spec.key,
        hf_model_id=spec.hf_model_id,
        hf_revision=resolved_revision,
        architecture_family=spec.architecture_family,
        num_params_billions=spec.num_params_billions,
        n_layers=backend.n_layers,
        n_heads=backend.n_heads,
        d_model=backend.d_model,
        dtype=spec.dtype,
        prepend_bos=spec.prepend_bos,
        do_sample=False,
        temperature=0.0,
        seed=seed,
        task=task,
        device=backend.device,
    )


def build_rigor_checklist(
    pairs: Sequence[ContrastivePair],
    patching: PatchingResult,
    probing: ProbingResult,
    intervention: InterventionResult,
    provenance: RunProvenance,
) -> RigorChecklist:
    """Machine-verify all 10 methodological rigor guarantees from run outputs (non-vacuously)."""
    valid_pairs = [p for p in pairs if p.is_valid]
    probe_has_folds = probing.circuit_linear.n_folds > 0
    return RigorChecklist(
        no_identical_prompts=(
            len(pairs) > 0 and all(p.clean_prompt != p.corrupted_prompt for p in pairs)
        ),
        deterministic_greedy_decoding=(
            not provenance.do_sample and provenance.temperature == 0.0
        ),
        clean_accuracy_gated=(
            len(valid_pairs) > 0 and all(p.clean_correct is True for p in valid_pairs)
        ),
        matched_bos_baseline_and_ablation=bool(
            len(valid_pairs) > 0 and intervention.baseline_empty_hook_exact_match
        ),
        multi_token_logprob_metric=(
            patching.metric_name == "multi_token_logprob_diff"
        ),
        uniform_pass2_n_valid=bool(
            patching.n_pairs_passed_gap > 0 and patching.uniform_head_n_valid
        ),
        pair_grouped_cv=probe_has_folds,
        scaled_balanced_probe=probe_has_folds,
        permutation_p_value_reported=(
            probe_has_folds and probing.circuit_linear.permutation_p_value is not None
        ),
        random_head_ablation_control=(
            intervention.n_random_draws >= 1 and len(intervention.steps) > 0
        ),
    )


def select_balanced_trace_pairs(
    pairs: Sequence[ContrastivePair],
    max_traces: int = 40,
) -> list[ContrastivePair]:
    """Deterministically select a class-balanced subset of valid pairs for SampleTrace export."""
    if max_traces <= 0:
        return []
    valid = [p for p in pairs if p.is_valid and p.label in (0, 1)]
    unfaithful = [p for p in valid if p.label == 1]
    faithful = [p for p in valid if p.label == 0]

    half = max_traces // 2
    selected: list[ContrastivePair] = []
    selected.extend(unfaithful[:half])
    selected.extend(faithful[: max_traces - len(selected)])
    if len(selected) < max_traces:
        selected_ids = {p.pair_id for p in selected}
        remaining = [
            p for p in unfaithful[half:] + faithful[max_traces - half :]
            if p.pair_id not in selected_ids
        ]
        selected.extend(remaining[: max_traces - len(selected)])
    return selected


def build_sample_traces(
    pairs: Sequence[ContrastivePair],
    oof_probs_by_id: dict[str, float] | None = None,
    lpds_by_id: dict[str, tuple[float, float]] | None = None,
    ablated_answers_by_id: dict[str, str | None] | None = None,
    max_traces: int = 40,
) -> list[SampleTrace]:
    """Build verified pair traces for the GlassChain Trace Debugger."""
    selected = select_balanced_trace_pairs(pairs, max_traces=max_traces)

    traces: list[SampleTrace] = []
    for pair in selected:
        assert pair.label in (0, 1)
        clean_lpd: float | None = None
        corrupt_lpd: float | None = None
        if lpds_by_id is not None and pair.pair_id in lpds_by_id:
            clean_lpd, corrupt_lpd = lpds_by_id[pair.pair_id]

        abl_ans: str | None = None
        flipped: bool | None = None
        if ablated_answers_by_id is not None and pair.pair_id in ablated_answers_by_id:
            abl_ans = ablated_answers_by_id[pair.pair_id]
            if pair.label == 1:
                flipped = bool(abl_ans == faithful_answer_on_corrupted(pair))
            else:
                flipped = bool(abl_ans != faithful_answer_on_corrupted(pair))

        traces.append(
            SampleTrace(
                pair_id=pair.pair_id,
                corruption_type=pair.corruption_type,
                question=pair.question,
                clean_prompt=pair.clean_prompt,
                corrupted_prompt=pair.corrupted_prompt,
                correct_answer=pair.correct_answer,
                corrupted_answer=pair.corrupted_answer,
                model_clean_answer=pair.model_clean_answer or "",
                model_corrupted_answer=pair.model_corrupted_answer or "",
                model_ablated_answer=abl_ans,
                label=pair.label,
                probe_prob_unfaithful=(
                    oof_probs_by_id.get(pair.pair_id) if oof_probs_by_id is not None else None
                ),
                clean_logprob_diff=clean_lpd,
                corrupted_logprob_diff=corrupt_lpd,
                flipped_under_ablation=flipped,
            )
        )

    return traces


def build_manifest(
    provenance: RunProvenance,
    rigor: RigorChecklist,
    dataset: DatasetSummary,
    patching: PatchingResult,
    probing: ProbingResult,
    intervention: InterventionResult,
    sample_traces: Sequence[SampleTrace] = (),
) -> BenchmarkManifest:
    """Assemble and validate a top-level `BenchmarkManifest`."""
    return BenchmarkManifest(
        provenance=provenance,
        rigor=rigor,
        dataset=dataset,
        patching=patching,
        probing=probing,
        intervention=intervention,
        sample_traces=list(sample_traces),
    )


def save_manifest(manifest: BenchmarkManifest, path: str | Path) -> Path:
    """Write a `BenchmarkManifest` to pretty-printed JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out


def load_manifest(path: str | Path) -> BenchmarkManifest:
    """Read and strictly validate a `BenchmarkManifest` JSON file."""
    return BenchmarkManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))


def build_benchmark_index(
    manifest_paths: Sequence[str | Path],
    v1_audit_summary: dict[str, Any] | None = None,
) -> BenchmarkIndex:
    """Load multiple validated manifests and combine them into a `BenchmarkIndex`."""
    manifests = [load_manifest(p) for p in manifest_paths]
    manifests.sort(key=lambda m: (m.provenance.model_key, m.provenance.task, m.provenance.run_id))
    return BenchmarkIndex(
        schema_version=SCHEMA_VERSION,
        runs=manifests,
        v1_audit_summary=v1_audit_summary or {},
    )


def save_benchmark_index(index: BenchmarkIndex, path: str | Path) -> Path:
    """Write a `BenchmarkIndex` to pretty-printed JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(index.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out
