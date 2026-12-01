"""End-to-end pipeline, manifest validation, HF export, and CLI subcommand tests."""

from __future__ import annotations

import json
from pathlib import Path

from cot_faithfulness.cli import main, run_benchmark_pipeline
from cot_faithfulness.export import (
    export_to_hf_hub,
    load_manifest,
    load_pairs_jsonl,
    save_manifest,
    save_pairs_jsonl,
)
from cot_faithfulness.schema import BenchmarkIndex
from tests.conftest import MockModelBackend


def test_cli_list_models_list_tasks_and_generate_preview(
    tmp_path: Path, capsys: object
) -> None:
    assert main(["list-models", "--json"]) == 0
    models_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    keys = {m["key"] for m in models_out}
    assert {"gpt2-small", "qwen25-1.5b-instruct", "gemma2-2b-it", "llama32-3b-instruct"} <= keys

    assert main(["list-tasks", "--json"]) == 0
    tasks_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert {t["name"] for t in tasks_out} == {"arithmetic", "hint_mcq"}

    jsonl_path = tmp_path / "preview.jsonl"
    assert (
        main(
            [
                "generate-preview",
                "--task",
                "arithmetic",
                "--n-pairs",
                "12",
                "--seed",
                "42",
                "--output",
                str(jsonl_path),
                "--json",
            ]
        )
        == 0
    )
    preview_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert len(preview_out) == 12
    reloaded = load_pairs_jsonl(jsonl_path)
    assert len(reloaded) == 12


def test_end_to_end_pipeline_manifest_compare_and_hf_dry_run(
    tmp_path: Path,
    mock_backend: MockModelBackend,
    null_noise_backend: MockModelBackend,
    capsys: object,
) -> None:
    """Exercise the entire 5-stage pipeline on CPU and validate CLI `validate-manifest`, `compare`, and `export-hf`."""
    manifest_sig, pairs_sig = run_benchmark_pipeline(
        backend=mock_backend,
        task_name="arithmetic",
        n_pairs=60,
        top_k_layers=2,
        min_gap=0.5,
        target_subset="unfaithful_only",
        ablation_method="mean",
        k_values=(1, 2),
        n_random_draws=3,
        n_permutations=100,
        n_bootstrap=200,
        n_splits=5,
        seed=42,
        status="smoke_test",
        include_mlp_probe=False,
    )

    # All 10 rigor guarantees must pass!
    rigor_flags = manifest_sig.rigor.model_dump()
    assert all(rigor_flags.values()), f"Expected all rigor flags True, got {rigor_flags}"

    # Ground-truth circuit discovered, probe significant, ablation lifts over random
    assert set(manifest_sig.patching.top_k_layers) == {3, 4}
    assert manifest_sig.patching.top_circuit_heads[:2] == ["L3H1", "L4H2"]
    assert manifest_sig.probing.circuit_linear.significant_above_chance is True
    assert manifest_sig.probing.dual_metric.gated_valid is True
    assert manifest_sig.intervention.best_lift_over_random > 0.5
    assert len(manifest_sig.sample_traces) > 0

    # Also run on null-noise backend -> dual metric MUST gate as probe_at_chance
    manifest_null, _ = run_benchmark_pipeline(
        backend=null_noise_backend,
        task_name="arithmetic",
        n_pairs=60,
        top_k_layers=2,
        min_gap=0.5,
        target_subset="unfaithful_only",
        ablation_method="mean",
        k_values=(1, 2),
        n_random_draws=2,
        n_permutations=60,
        n_bootstrap=200,
        n_splits=5,
        seed=42,
        status="smoke_test",
        include_mlp_probe=False,
    )
    assert manifest_null.probing.circuit_linear.significant_above_chance is False
    assert manifest_null.probing.dual_metric.gated_valid is False
    assert manifest_null.probing.dual_metric.interpretation == "probe_at_chance"

    # Save manifests and test CLI validate-manifest + compare
    m1_path = save_manifest(manifest_sig, tmp_path / "run_sig.json")
    m2_path = save_manifest(manifest_null, tmp_path / "run_null.json")
    assert load_manifest(m1_path).provenance.run_id == manifest_sig.provenance.run_id

    assert main(["validate-manifest", str(m1_path), str(m2_path)]) == 0
    _ = capsys.readouterr()  # type: ignore[attr-defined]

    index_path = tmp_path / "benchmark_index.json"
    assert main(["compare", str(m1_path), str(m2_path), "--output-index", str(index_path)]) == 0
    _ = capsys.readouterr()  # type: ignore[attr-defined]
    loaded_idx = BenchmarkIndex.model_validate_json(index_path.read_text(encoding="utf-8"))
    assert len(loaded_idx.runs) == 2

    # Validate bad manifest returns non-zero exit code
    bad_path = tmp_path / "bad.json"
    bad_path.write_text('{"invalid": true}', encoding="utf-8")
    assert main(["validate-manifest", str(bad_path)]) == 1
    _ = capsys.readouterr()  # type: ignore[attr-defined]

    # Validate HF export dry-run via both API and CLI
    pairs_path = save_pairs_jsonl(pairs_sig, tmp_path / "pairs.jsonl")
    hf_res = export_to_hf_hub(pairs_sig, repo_id="test-org/glasschain", dry_run=True)
    assert hf_res["n_records"] == 60
    assert hf_res["pushed"] is False
    assert (
        main(
            [
                "export-hf",
                "--input",
                str(pairs_path),
                "--repo-id",
                "test-org/glasschain",
                "--dry-run",
            ]
        )
        == 0
    )
    cli_hf = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert cli_hf["n_records"] == 60
