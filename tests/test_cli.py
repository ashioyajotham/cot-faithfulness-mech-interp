"""End-to-end pipeline, manifest validation, banner, HF export, and CLI subcommand tests."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from cot_faithfulness import cli
from cot_faithfulness.banner import maybe_print_banner, render_banner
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


class _FakeTTYStream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_banner_tty_color_and_suppression(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ASCII banner renders cleanly with ANSI color on TTY and suppresses cleanly when piped or disabled."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("GLASSCHAIN_NO_BANNER", raising=False)

    plain = render_banner(color=False)
    assert "\033[" not in plain
    assert "██████╗" in plain
    assert "[STEP 1] ──▶ [STEP 2] ──▶ [ANSWER]" in plain
    assert "hidden shortcut?" in plain

    colored = render_banner(color=True)
    assert "\033[1;38;5;42m" in colored
    assert "\033[1;38;5;214m" in colored

    # Auto-suppressed on non-TTY stream
    pipe_stream = _FakeTTYStream(tty=False)
    assert maybe_print_banner(no_banner=False, stream=pipe_stream) is False
    assert pipe_stream.getvalue() == ""

    # Printed with ANSI colors on TTY stream
    tty_stream = _FakeTTYStream(tty=True)
    assert maybe_print_banner(no_banner=False, stream=tty_stream) is True
    assert "\033[1;38;5;42m" in tty_stream.getvalue()

    # Suppressed with no_banner=True
    tty_suppressed = _FakeTTYStream(tty=True)
    assert maybe_print_banner(no_banner=True, stream=tty_suppressed) is False
    assert tty_suppressed.getvalue() == ""

    # Suppressed with GLASSCHAIN_NO_BANNER=1
    monkeypatch.setenv("GLASSCHAIN_NO_BANNER", "1")
    tty_env_suppressed = _FakeTTYStream(tty=True)
    assert maybe_print_banner(no_banner=False, stream=tty_env_suppressed) is False
    assert tty_env_suppressed.getvalue() == ""
    monkeypatch.delenv("GLASSCHAIN_NO_BANNER", raising=False)

    # NO_COLOR disables ANSI codes even on a TTY
    monkeypatch.setenv("NO_COLOR", "1")
    tty_no_color = _FakeTTYStream(tty=True)
    assert maybe_print_banner(no_banner=False, stream=tty_no_color) is True
    assert "\033[" not in tty_no_color.getvalue()
    assert "hidden shortcut?" in tty_no_color.getvalue()


def test_cli_banner_subcommand_and_no_banner_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["banner", "--no-color"]) == 0
    out = capsys.readouterr().out
    assert "██████╗" in out
    assert "\033[" not in out

    assert main(["--no-banner", "list-models", "--json"]) == 0
    models_out = json.loads(capsys.readouterr().out)
    assert any(m["key"] == "gemma2-2b-it" and m["d_head"] == 256 for m in models_out)


def test_cli_list_models_list_tasks_and_generate_preview(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["list-models", "--json"]) == 0
    models_out = json.loads(capsys.readouterr().out)
    keys = {m["key"] for m in models_out}
    assert {"gpt2-small", "qwen25-1.5b-instruct", "gemma2-2b-it", "llama32-3b-instruct"} <= keys

    assert main(["list-tasks", "--json"]) == 0
    tasks_out = json.loads(capsys.readouterr().out)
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
    preview_out = json.loads(capsys.readouterr().out)
    assert len(preview_out) == 12
    reloaded = load_pairs_jsonl(jsonl_path)
    assert len(reloaded) == 12


def test_cli_run_out_directory_and_file_modes_and_clean_errors(
    tmp_path: Path,
    mock_backend: MockModelBackend,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--out <existing_dir>` writes manifest.json + dataset.jsonl, and clean exit code 2 on errors."""
    monkeypatch.setattr(
        cli,
        "TransformerLensBackend",
        lambda model_key, device="auto", hf_revision=None: mock_backend,
    )

    # 1. Existing directory via `--out` writes manifest.json AND dataset.jsonl
    existing_dir = tmp_path / "run_dir"
    existing_dir.mkdir()
    rc = main(
        [
            "run",
            "--model",
            "gpt2-small",
            "--task",
            "arithmetic",
            "--n-pairs",
            "24",
            "--top-k-layers",
            "2",
            "--k-values",
            "1,2",
            "--n-random-draws",
            "2",
            "--n-permutations",
            "4",
            "--n-bootstrap",
            "50",
            "--out",
            str(existing_dir),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    manifest_file = existing_dir / "manifest.json"
    dataset_file = existing_dir / "dataset.jsonl"
    assert manifest_file.is_file()
    assert dataset_file.is_file()
    loaded = load_manifest(manifest_file)
    assert loaded.dataset.n_generated == 24
    assert len(load_pairs_jsonl(dataset_file)) == 24

    # 2. Explicit `.json` file path writes only manifest unless `--pairs-output` is given
    json_out = tmp_path / "single_manifest.json"
    rc2 = main(
        [
            "run",
            "--model",
            "gpt2-small",
            "--task",
            "arithmetic",
            "--n-pairs",
            "20",
            "--top-k-layers",
            "2",
            "--k-values",
            "1",
            "--n-random-draws",
            "1",
            "--n-permutations",
            "4",
            "--n-bootstrap",
            "50",
            "--output",
            str(json_out),
        ]
    )
    assert rc2 == 0
    _ = capsys.readouterr()
    assert json_out.is_file()
    assert not (tmp_path / "dataset.jsonl").exists()

    # 3. Clean error handling (ImportError -> exit code 2, clean message, no raw traceback)
    def _raise_import(*_a: object, **_kw: object) -> object:
        raise ImportError("Install with: pip install 'glasschain[models]'")

    monkeypatch.setattr(cli, "TransformerLensBackend", _raise_import)
    rc_err = main(
        ["run", "--model", "gpt2-small", "--task", "arithmetic", "--out", str(tmp_path / "err")]
    )
    assert rc_err == 2
    err_text = capsys.readouterr().err
    assert "Error:" in err_text
    assert "glasschain[models]" in err_text


def test_non_vacuous_rigor_checklist_when_no_valid_pairs() -> None:
    """Verify RigorChecklist flags are False (never vacuously True) when 0 pairs pass clean accuracy."""
    all_wrong_backend = MockModelBackend(clean_error_rate=1.0)
    manifest, _ = run_benchmark_pipeline(
        backend=all_wrong_backend,
        task_name="arithmetic",
        n_pairs=12,
        top_k_layers=2,
        k_values=(1,),
        n_random_draws=2,
        n_permutations=10,
        n_bootstrap=20,
        include_mlp_probe=False,
    )
    assert manifest.dataset.n_valid == 0
    assert manifest.rigor.clean_accuracy_gated is False
    assert manifest.rigor.matched_bos_baseline_and_ablation is False
    assert manifest.rigor.uniform_pass2_n_valid is False
    assert manifest.rigor.pair_grouped_cv is False
    assert manifest.rigor.scaled_balanced_probe is False
    assert manifest.rigor.permutation_p_value_reported is False
    assert manifest.rigor.random_head_ablation_control is False


def test_end_to_end_pipeline_manifest_compare_and_hf_dry_run(
    tmp_path: Path,
    mock_backend: MockModelBackend,
    null_noise_backend: MockModelBackend,
    capsys: pytest.CaptureFixture[str],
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
        max_traces=16,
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
    assert len(manifest_sig.sample_traces) == 16
    # Every balanced sample trace must have its ablated answer populated (exact trace alignment!)
    assert all(t.model_ablated_answer is not None for t in manifest_sig.sample_traces)
    assert all(t.flipped_under_ablation is not None for t in manifest_sig.sample_traces)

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
    _ = capsys.readouterr()

    index_path = tmp_path / "benchmark_index.json"
    assert main(["compare", str(m1_path), str(m2_path), "--output-index", str(index_path)]) == 0
    _ = capsys.readouterr()
    loaded_idx = BenchmarkIndex.model_validate_json(index_path.read_text(encoding="utf-8"))
    assert len(loaded_idx.runs) == 2

    # Validate bad manifest returns non-zero exit code
    bad_path = tmp_path / "bad.json"
    bad_path.write_text('{"invalid": true}', encoding="utf-8")
    assert main(["validate-manifest", str(bad_path)]) == 1
    _ = capsys.readouterr()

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
    cli_hf = json.loads(capsys.readouterr().out)
    assert cli_hf["n_records"] == 60


def test_bare_cli_invocation_prints_help_and_exits_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Running bare `glasschain` in non-TTY / CI mode prints quick-start help and exits 0 (never hangs)."""
    rc = main([])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Quick start:" in captured.out
    assert "list-models" in captured.out
    assert captured.err == ""


def test_bare_cli_interactive_tty_launches_tui_and_respects_no_tui(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Bare `glasschain` launches persistent TUI on interactive TTY unless `--no-tui` is set."""
    launched: list[tuple[object, object]] = []

    def _fake_launch(manifest_path: object = None, theme: object = "dark") -> None:
        launched.append((manifest_path, theme))

    monkeypatch.setattr(cli, "launch_tui", _fake_launch)
    monkeypatch.setattr(cli, "_is_interactive_tty", lambda: True)

    # Interactive bare invocation -> launches TUI
    assert main([]) == 0
    assert launched == [(None, "dark")]

    # Interactive with `--no-tui` -> prints help & exits 0 without launching TUI
    launched.clear()
    assert main(["--no-tui", "--no-banner"]) == 0
    assert launched == []
    out = capsys.readouterr().out
    assert "Quick start:" in out

    # Explicit `glasschain tui --manifest foo.json --theme light` -> forwards args
    assert main(["tui", "--manifest", "foo.json", "--theme", "light"]) == 0
    assert launched == [("foo.json", "light")]


def test_cli_rich_tty_subcommands_render_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct subcommands render sleek Rich tables on TTY without ugly `-----` dashed rules."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    tty_out = _FakeTTYStream(tty=True)
    monkeypatch.setattr(cli.sys, "stdout", tty_out)

    assert main(["--no-banner", "list-models"]) == 0
    models_text = tty_out.getvalue()
    assert "gemma2-2b-it" in models_text
    assert "----------" not in models_text

    tty_out2 = _FakeTTYStream(tty=True)
    monkeypatch.setattr(cli.sys, "stdout", tty_out2)
    assert main(["--no-banner", "list-tasks"]) == 0
    tasks_text = tty_out2.getvalue()
    assert "arithmetic" in tasks_text
    assert "hint_mcq" in tasks_text

    tty_out3 = _FakeTTYStream(tty=True)
    monkeypatch.setattr(cli.sys, "stdout", tty_out3)
    assert main(["--no-banner", "generate-preview", "--task", "arithmetic", "--n-pairs", "2"]) == 0
    prev_text = tty_out3.getvalue()
    assert "arith_0000" in prev_text


