"""Tests for scripts/bump_version.py and GitHub Actions release workflows."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BUMP_SCRIPT = REPO_ROOT / "scripts" / "bump_version.py"
PUBLISH_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "publish-pypi.yml"
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"


def _load_bump_module():
    spec = importlib.util.spec_from_file_location("bump_version", BUMP_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bump_mod = _load_bump_module()


def _seed_temp_repo(
    tmp_path: Path,
    *,
    pyproject_version: str = "2.2.0",
    module_version: str = "2.2.0",
    extra_toml: str = "",
) -> Path:
    """Create a temporary repo copy with pyproject.toml and src/cot_faithfulness/_version.py."""
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    current_real = bump_mod.read_pyproject_version(REPO_ROOT / "pyproject.toml")
    pyproject_text = pyproject_text.replace(
        f'version = "{current_real}"', f'version = "{pyproject_version}"', 1
    )
    if extra_toml:
        pyproject_text = f"{pyproject_text.rstrip()}\n\n{extra_toml.strip()}\n"

    (tmp_path / "pyproject.toml").write_text(pyproject_text, encoding="utf-8")

    version_file = tmp_path / "src" / "cot_faithfulness" / "_version.py"
    version_file.parent.mkdir(parents=True, exist_ok=True)
    version_file.write_text(
        '"""Single-sourced package version for GlassChain."""\n\n'
        "from __future__ import annotations\n\n"
        f'__version__ = "{module_version}"\n',
        encoding="utf-8",
    )
    return tmp_path


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(BUMP_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _load_workflow_yaml(path: Path) -> dict[str, Any]:
    """Load a GitHub Actions workflow YAML file (PyYAML when installed, stdlib fallback in minimal CI)."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        return _parse_simple_yaml(text)
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict), f"Expected mapping at root of {path}"
    return loaded


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val == "true":
        return True
    if val == "false":
        return False
    return val


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal indentation-based YAML parser for GitHub Actions workflow files (CI fallback)."""
    lines = text.splitlines()

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        mapping: dict[str, Any] = {}
        seq: list[Any] | None = None

        while idx < len(lines):
            raw = lines[idx]
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                idx += 1
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            if indent < min_indent:
                break

            if stripped.startswith("- "):
                if seq is None:
                    seq = []
                item_text = stripped[2:].strip()
                if ":" in item_text and not item_text.startswith(("'", '"')):
                    k, v = item_text.split(":", 1)
                    item: dict[str, Any] = {k.strip(): _parse_scalar(v) if v.strip() else None}
                    idx += 1
                    if idx < len(lines):
                        nxt_idx = idx
                        while nxt_idx < len(lines) and (
                            not lines[nxt_idx].strip() or lines[nxt_idx].strip().startswith("#")
                        ):
                            nxt_idx += 1
                        if nxt_idx < len(lines):
                            nxt_indent = len(lines[nxt_idx]) - len(lines[nxt_idx].lstrip(" "))
                            if nxt_indent > indent:
                                extra, idx = parse_block(nxt_idx, nxt_indent)
                                if isinstance(extra, dict):
                                    item.update(extra)
                    seq.append(item)
                else:
                    seq.append(_parse_scalar(item_text))
                    idx += 1
                continue

            if ":" not in stripped:
                idx += 1
                continue

            key, rest = stripped.split(":", 1)
            key = key.strip().strip("'\"")
            rest = rest.strip()
            idx += 1

            if rest in ("|", "|-", ">", ">-"):
                block_lines: list[str] = []
                while idx < len(lines):
                    b_raw = lines[idx]
                    if not b_raw.strip():
                        block_lines.append("")
                        idx += 1
                        continue
                    b_indent = len(b_raw) - len(b_raw.lstrip(" "))
                    if b_indent <= indent:
                        break
                    block_lines.append(b_raw.strip())
                    idx += 1
                joiner = " " if rest.startswith(">") else "\n"
                mapping[key] = joiner.join(block_lines).strip()
            elif rest == "":
                nxt_idx = idx
                while nxt_idx < len(lines) and (
                    not lines[nxt_idx].strip() or lines[nxt_idx].strip().startswith("#")
                ):
                    nxt_idx += 1
                if nxt_idx < len(lines):
                    nxt_indent = len(lines[nxt_idx]) - len(lines[nxt_idx].lstrip(" "))
                    if nxt_indent > indent:
                        val, idx = parse_block(nxt_idx, nxt_indent)
                        mapping[key] = val
                    else:
                        mapping[key] = None
                else:
                    mapping[key] = None
            else:
                mapping[key] = _parse_scalar(rest)

        return (seq if seq is not None else mapping), idx

    parsed, _ = parse_block(0, 0)
    assert isinstance(parsed, dict)
    return parsed


def _get_triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    # PyYAML (YAML 1.1) parses bare `on:` as boolean True.
    triggers = workflow.get("on")
    if triggers is None:
        triggers = workflow.get(True)
    assert isinstance(triggers, dict)
    return triggers


# ---------------------------------------------------------------------------
# Version bump CLI & logic tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "arg", "expected"),
    [
        ("2.2.0", "patch", "2.2.1"),
        ("2.2.5", "minor", "2.3.0"),
        ("2.2.0", "minor", "2.3.0"),
        ("2.4.9", "major", "3.0.0"),
        ("2.2.0", "major", "3.0.0"),
        ("2.2.0", "2.5.0", "2.5.0"),
        ("2.2.0", "10.0.1", "10.0.1"),
    ],
)
def test_bump_levels_and_explicit_semver(
    tmp_path: Path, start: str, arg: str, expected: str
) -> None:
    repo = _seed_temp_repo(tmp_path, pyproject_version=start, module_version=start)
    result = _run_cli(arg, "--root", str(repo))
    assert result.returncode == 0, result.stderr
    assert f"{start} -> {expected}" in result.stdout
    assert bump_mod.read_pyproject_version(repo / "pyproject.toml") == expected
    assert bump_mod.read_module_version(repo / "src/cot_faithfulness/_version.py") == expected


def test_only_updates_project_version_not_other_tables(tmp_path: Path) -> None:
    repo = _seed_temp_repo(
        tmp_path,
        pyproject_version="2.2.0",
        module_version="2.2.0",
        extra_toml='[tool.custom_demo]\nversion = "9.9.9"\n',
    )
    result = _run_cli("patch", "--root", str(repo))
    assert result.returncode == 0, result.stderr
    pyproject_text = (repo / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "2.2.1"' in pyproject_text
    assert 'version = "9.9.9"' in pyproject_text


@pytest.mark.parametrize(
    "bad_version",
    ["v2.3.0", "2.3", "2.3.0.1", "2.3.0-rc1", "01.2.3", "-1.0.0", "not-a-version", ""],
)
def test_invalid_semver_errors_without_modifying_files(tmp_path: Path, bad_version: str) -> None:
    repo = _seed_temp_repo(tmp_path, pyproject_version="2.2.0", module_version="2.2.0")
    before_pyproject = (repo / "pyproject.toml").read_text(encoding="utf-8")
    before_module = (repo / "src/cot_faithfulness/_version.py").read_text(encoding="utf-8")

    result = _run_cli("--root", str(repo), "--", bad_version)
    assert result.returncode != 0
    assert "Invalid semantic version" in result.stderr
    assert (repo / "pyproject.toml").read_text(encoding="utf-8") == before_pyproject
    assert (repo / "src/cot_faithfulness/_version.py").read_text(encoding="utf-8") == before_module


def test_mismatch_guard_rejects_diverged_versions(tmp_path: Path) -> None:
    repo = _seed_temp_repo(tmp_path, pyproject_version="2.2.0", module_version="2.1.9")
    before_pyproject = (repo / "pyproject.toml").read_text(encoding="utf-8")
    before_module = (repo / "src/cot_faithfulness/_version.py").read_text(encoding="utf-8")

    result = _run_cli("patch", "--root", str(repo))
    assert result.returncode != 0
    assert "Version mismatch" in result.stderr
    assert (repo / "pyproject.toml").read_text(encoding="utf-8") == before_pyproject
    assert (repo / "src/cot_faithfulness/_version.py").read_text(encoding="utf-8") == before_module


def test_dry_run_is_noop(tmp_path: Path) -> None:
    repo = _seed_temp_repo(tmp_path, pyproject_version="2.2.0", module_version="2.2.0")
    before_pyproject = (repo / "pyproject.toml").read_text(encoding="utf-8")
    before_module = (repo / "src/cot_faithfulness/_version.py").read_text(encoding="utf-8")

    result = _run_cli("minor", "--dry-run", "--root", str(repo))
    assert result.returncode == 0, result.stderr
    assert "2.2.0 -> 2.3.0" in result.stdout
    assert (repo / "pyproject.toml").read_text(encoding="utf-8") == before_pyproject
    assert (repo / "src/cot_faithfulness/_version.py").read_text(encoding="utf-8") == before_module


def test_print_next_outputs_only_version(tmp_path: Path) -> None:
    repo = _seed_temp_repo(tmp_path, pyproject_version="2.2.0", module_version="2.2.0")

    dry = _run_cli("patch", "--dry-run", "--print-next", "--root", str(repo))
    assert dry.returncode == 0, dry.stderr
    assert dry.stdout == "2.2.1\n"
    assert bump_mod.read_current_version(repo) == "2.2.0"

    applied = _run_cli("patch", "--print-next", "--root", str(repo))
    assert applied.returncode == 0, applied.stderr
    assert applied.stdout == "2.2.1\n"
    assert bump_mod.read_current_version(repo) == "2.2.1"


def test_git_commit_and_annotated_tag(tmp_path: Path) -> None:
    repo = _seed_temp_repo(tmp_path, pyproject_version="2.2.0", module_version="2.2.0")

    def git(*cmd: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *cmd],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )

    git("init", "-b", "main")
    git("config", "user.name", "Test Bot")
    git("config", "user.email", "test@example.com")
    git("add", ".")
    git("commit", "-m", "Initial commit")

    # --tag should auto-commit the dirty bumped files and create annotated tag v2.2.1
    result = _run_cli("patch", "--tag", "--root", str(repo))
    assert result.returncode == 0, result.stderr

    log_subject = git("log", "-1", "--pretty=%s").stdout.strip()
    assert log_subject == "Release v2.2.1"

    tag_type = git("cat-file", "-t", "v2.2.1").stdout.strip()
    assert tag_type == "tag"
    assert git("status", "--porcelain").stdout.strip() == ""


# ---------------------------------------------------------------------------
# GitHub Actions workflow YAML validation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("parser_mode", ["default", "stdlib_fallback"])
def test_publish_pypi_workflow_yaml_and_reusable_contract(parser_mode: str) -> None:
    wf = (
        _load_workflow_yaml(PUBLISH_WORKFLOW)
        if parser_mode == "default"
        else _parse_simple_yaml(PUBLISH_WORKFLOW.read_text(encoding="utf-8"))
    )
    triggers = _get_triggers(wf)

    assert "push" in triggers
    assert "v*" in triggers["push"]["tags"]
    assert "workflow_dispatch" in triggers
    assert "workflow_call" in triggers

    call_inputs = triggers["workflow_call"]["inputs"]
    assert call_inputs["target"]["type"] == "string"
    assert call_inputs["target"]["default"] == "pypi"
    assert call_inputs["release_tag"]["type"] == "string"
    assert call_inputs["release_tag"]["default"] == ""

    jobs = wf["jobs"]
    assert set(jobs.keys()) >= {
        "verify",
        "build",
        "publish-testpypi",
        "publish-pypi",
        "github-release",
    }
    assert jobs["build"]["needs"] == "verify"
    assert jobs["publish-testpypi"]["needs"] == "build"
    assert jobs["publish-pypi"]["needs"] == "build"
    assert jobs["github-release"]["needs"] == "publish-pypi"

    raw_text = PUBLISH_WORKFLOW.read_text(encoding="utf-8")
    assert "inputs.release_tag || github.ref_name" in raw_text
    assert "ref: ${{ inputs.release_tag }}" in raw_text


@pytest.mark.parametrize("parser_mode", ["default", "stdlib_fallback"])
def test_release_workflow_yaml_and_job_wiring(parser_mode: str) -> None:
    wf = (
        _load_workflow_yaml(RELEASE_WORKFLOW)
        if parser_mode == "default"
        else _parse_simple_yaml(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    )
    triggers = _get_triggers(wf)

    assert "workflow_dispatch" in triggers
    dispatch_inputs = triggers["workflow_dispatch"]["inputs"]

    assert dispatch_inputs["bump"]["type"] == "choice"
    assert dispatch_inputs["bump"]["default"] == "patch"
    assert dispatch_inputs["bump"]["options"] == ["patch", "minor", "major"]

    assert dispatch_inputs["target"]["type"] == "choice"
    assert dispatch_inputs["target"]["default"] == "pypi"
    assert dispatch_inputs["target"]["options"] == ["pypi", "testpypi"]

    jobs = wf["jobs"]
    assert "bump-and-tag" in jobs
    assert "publish" in jobs

    bump_job = jobs["bump-and-tag"]
    assert bump_job["permissions"]["contents"] == "write"
    assert "tag" in bump_job["outputs"]

    publish_job = jobs["publish"]
    assert publish_job["needs"] == "bump-and-tag"
    assert publish_job["uses"] == "./.github/workflows/publish-pypi.yml"
    assert publish_job["secrets"] == "inherit"
    assert publish_job["permissions"] == {"contents": "write", "id-token": "write"}
    assert publish_job["with"]["target"] == "${{ inputs.target }}"
    assert publish_job["with"]["release_tag"] == "${{ needs.bump-and-tag.outputs.tag }}"
