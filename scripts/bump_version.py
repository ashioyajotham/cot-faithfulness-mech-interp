#!/usr/bin/env python3
"""Bump GlassChain's semantic version consistently across pyproject.toml and _version.py.

Usage examples:
    python scripts/bump_version.py patch
    python scripts/bump_version.py minor --dry-run
    python scripts/bump_version.py major --commit --tag --push
    python scripts/bump_version.py 2.3.0 --print-next
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]

SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")
PYPROJECT_VERSION_RE = re.compile(
    r"^(\s*version\s*=\s*)([\"'])([^\"']+)(\2)(\s*(?:#.*)?)$"
)
MODULE_VERSION_RE = re.compile(
    r"^(\s*__version__\s*=\s*)([\"'])([^\"']+)(\2)(\s*(?:#.*)?)$"
)

PYPROJECT_REL = Path("pyproject.toml")
VERSION_MODULE_REL = Path("src/cot_faithfulness/_version.py")
DEFAULT_ROOT = Path(__file__).resolve().parent.parent


class VersionBumpError(ValueError):
    """Raised when version validation, parsing, or file synchronization fails."""


def parse_semver(version: str) -> tuple[int, int, int]:
    """Validate and parse a strict X.Y.Z semantic version string."""
    match = SEMVER_RE.fullmatch(version.strip())
    if not match:
        raise VersionBumpError(
            f"Invalid semantic version {version!r}: expected strict X.Y.Z (e.g. '2.3.0')."
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def compute_next_version(current: str, target: str) -> str:
    """Compute the next semantic version from `patch`, `minor`, `major`, or explicit `X.Y.Z`."""
    major, minor, patch = parse_semver(current)
    if target == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if target == "minor":
        return f"{major}.{minor + 1}.0"
    if target == "major":
        return f"{major + 1}.0.0"
    new_major, new_minor, new_patch = parse_semver(target)
    return f"{new_major}.{new_minor}.{new_patch}"


def _split_line_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    return line, ""


def read_pyproject_version(pyproject_path: Path) -> str:
    """Read `[project].version` from pyproject.toml."""
    if not pyproject_path.is_file():
        raise VersionBumpError(f"Missing file: {pyproject_path}")
    text = pyproject_path.read_text(encoding="utf-8")

    matches: list[str] = []
    current_section: str | None = None
    for raw_line in text.splitlines():
        sec_match = SECTION_RE.match(raw_line)
        if sec_match:
            current_section = sec_match.group(1).strip()
            continue
        if current_section == "project":
            ver_match = PYPROJECT_VERSION_RE.match(raw_line)
            if ver_match:
                matches.append(ver_match.group(3))

    if len(matches) != 1:
        raise VersionBumpError(
            f"Expected exactly one [project] version entry in {pyproject_path}, found {len(matches)}."
        )

    version = matches[0]
    if tomllib is not None:
        parsed = tomllib.loads(text)
        toml_ver = parsed.get("project", {}).get("version")
        if toml_ver != version:
            raise VersionBumpError(
                f"Parsed [project].version ({toml_ver!r}) disagrees with line match ({version!r}) in {pyproject_path}."
            )
    return version


def read_module_version(version_path: Path) -> str:
    """Read `__version__` from `src/cot_faithfulness/_version.py`."""
    if not version_path.is_file():
        raise VersionBumpError(f"Missing file: {version_path}")
    text = version_path.read_text(encoding="utf-8")

    matches: list[str] = []
    for raw_line in text.splitlines():
        ver_match = MODULE_VERSION_RE.match(raw_line)
        if ver_match:
            matches.append(ver_match.group(3))

    if len(matches) != 1:
        raise VersionBumpError(
            f"Expected exactly one __version__ assignment in {version_path}, found {len(matches)}."
        )
    return matches[0]


def read_current_version(root: Path) -> str:
    """Read and verify that pyproject.toml and _version.py agree on a valid semver."""
    pyproject_ver = read_pyproject_version(root / PYPROJECT_REL)
    module_ver = read_module_version(root / VERSION_MODULE_REL)
    parse_semver(pyproject_ver)
    parse_semver(module_ver)
    if pyproject_ver != module_ver:
        raise VersionBumpError(
            f"Version mismatch before bump: {PYPROJECT_REL} has {pyproject_ver!r} "
            f"but {VERSION_MODULE_REL} has {module_ver!r}."
        )
    return pyproject_ver


def update_pyproject_version(pyproject_path: Path, new_version: str) -> None:
    """Replace only `[project] version = \"...\"` in pyproject.toml."""
    parse_semver(new_version)
    text = pyproject_path.read_text(encoding="utf-8")
    out_lines: list[str] = []
    current_section: str | None = None
    replaced = 0

    for line in text.splitlines(keepends=True):
        body, ending = _split_line_ending(line)
        sec_match = SECTION_RE.match(body)
        if sec_match:
            current_section = sec_match.group(1).strip()
            out_lines.append(line)
            continue

        if current_section == "project":
            ver_match = PYPROJECT_VERSION_RE.match(body)
            if ver_match:
                replaced += 1
                prefix, quote, _old, closing_quote, suffix = ver_match.groups()
                out_lines.append(f"{prefix}{quote}{new_version}{closing_quote}{suffix}{ending}")
                continue

        out_lines.append(line)

    if replaced != 1:
        raise VersionBumpError(
            f"Expected to update exactly one [project] version entry in {pyproject_path}, updated {replaced}."
        )
    pyproject_path.write_text("".join(out_lines), encoding="utf-8")


def update_module_version(version_path: Path, new_version: str) -> None:
    """Replace only `__version__ = \"...\"` in `_version.py`."""
    parse_semver(new_version)
    text = version_path.read_text(encoding="utf-8")
    out_lines: list[str] = []
    replaced = 0

    for line in text.splitlines(keepends=True):
        body, ending = _split_line_ending(line)
        ver_match = MODULE_VERSION_RE.match(body)
        if ver_match:
            replaced += 1
            prefix, quote, _old, closing_quote, suffix = ver_match.groups()
            out_lines.append(f"{prefix}{quote}{new_version}{closing_quote}{suffix}{ending}")
            continue
        out_lines.append(line)

    if replaced != 1:
        raise VersionBumpError(
            f"Expected to update exactly one __version__ assignment in {version_path}, updated {replaced}."
        )
    version_path.write_text("".join(out_lines), encoding="utf-8")


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise VersionBumpError(f"git {' '.join(args)} failed: {detail}")
    return result


def _is_git_dirty(cwd: Path) -> bool:
    result = _run_git(["status", "--porcelain"], cwd=cwd)
    return bool(result.stdout.strip())


def _perform_git_actions(
    root: Path,
    new_version: str,
    *,
    commit: bool,
    tag: bool,
    push: bool,
) -> None:
    tag_name = f"v{new_version}"
    release_msg = f"Release {tag_name}"

    if push:
        tag = True

    should_commit = commit or (tag and _is_git_dirty(root))
    if should_commit:
        _run_git(["add", str(PYPROJECT_REL), str(VERSION_MODULE_REL)], cwd=root)
        staged = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=root,
            check=False,
        )
        if staged.returncode != 0:
            _run_git(["commit", "-m", release_msg], cwd=root)

    if tag:
        _run_git(["tag", "-a", tag_name, "-m", release_msg], cwd=root)

    if push:
        _run_git(["push", "origin", "main", tag_name], cwd=root)


def bump_version(
    target: str,
    *,
    root: Path = DEFAULT_ROOT,
    dry_run: bool = False,
    commit: bool = False,
    tag: bool = False,
    push: bool = False,
) -> tuple[str, str]:
    """Validate, compute, and optionally apply a version bump and git release actions."""
    current = read_current_version(root)
    next_version = compute_next_version(current, target)

    if not dry_run:
        pyproject_path = root / PYPROJECT_REL
        version_path = root / VERSION_MODULE_REL
        update_pyproject_version(pyproject_path, next_version)
        update_module_version(version_path, next_version)

        verified = read_current_version(root)
        if verified != next_version:
            raise VersionBumpError(
                f"Post-write verification failed: expected {next_version!r}, found {verified!r}."
            )

        if commit or tag or push:
            _perform_git_actions(root, next_version, commit=commit, tag=tag, push=push)

    return current, next_version


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Bump GlassChain's semantic version consistently across "
            "pyproject.toml and src/cot_faithfulness/_version.py."
        )
    )
    parser.add_argument(
        "target",
        help="Bump level ('patch', 'minor', 'major') or explicit strict semver 'X.Y.Z'.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and display the version bump without modifying files or running git actions.",
    )
    parser.add_argument(
        "--commit",
        action="store_true",
        help="Commit pyproject.toml and src/cot_faithfulness/_version.py as 'Release vX.Y.Z'.",
    )
    parser.add_argument(
        "--tag",
        action="store_true",
        help="Create annotated git tag 'vX.Y.Z' (implies --commit if the working tree is dirty).",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Push 'main' and annotated tag 'vX.Y.Z' to 'origin' (implies --tag).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Repository root directory (defaults to this repository).",
    )
    parser.add_argument(
        "--print-next",
        action="store_true",
        help="Print only the computed next version string (useful in GitHub Actions).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        current, next_version = bump_version(
            args.target,
            root=args.root.resolve(),
            dry_run=args.dry_run,
            commit=args.commit,
            tag=args.tag,
            push=args.push,
        )
    except VersionBumpError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.print_next:
        print(next_version)
    elif args.dry_run:
        print(f"[dry-run] {current} -> {next_version}")
    else:
        print(f"Bumped version: {current} -> {next_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
