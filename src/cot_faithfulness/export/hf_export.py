"""Validated JSONL and HuggingFace Hub dataset export for GlassChain."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cot_faithfulness.schema import ContrastivePair


def pairs_to_records(
    pairs: Sequence[ContrastivePair | dict[str, Any]],
    flatten_metadata: bool = False,
) -> list[dict[str, Any]]:
    """Validate every pair against `ContrastivePair` and convert to serializable records."""
    records: list[dict[str, Any]] = []
    for item in pairs:
        pair = (
            item
            if isinstance(item, ContrastivePair)
            else ContrastivePair.model_validate(item)
        )
        rec = pair.model_dump(mode="json")
        if flatten_metadata:
            rec["metadata_json"] = json.dumps(rec.pop("metadata"), sort_keys=True)
        records.append(rec)
    return records


def save_pairs_jsonl(
    pairs: Sequence[ContrastivePair],
    output_path: str | Path,
) -> Path:
    """Validate and save `ContrastivePair` objects to newline-delimited JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = pairs_to_records(pairs, flatten_metadata=False)
    lines = [json.dumps(rec, sort_keys=True) for rec in records]
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def load_pairs_jsonl(input_path: str | Path) -> list[ContrastivePair]:
    """Load and validate `ContrastivePair` objects from a JSONL file."""
    path = Path(input_path)
    pairs: list[ContrastivePair] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pairs.append(ContrastivePair.model_validate_json(stripped))
    return pairs


def export_to_hf_hub(
    pairs: Sequence[ContrastivePair | dict[str, Any]],
    repo_id: str,
    split: str = "train",
    private: bool = False,
    token: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate all pairs against `ContrastivePair` and push to HuggingFace Datasets Hub.

    Lazy-imports `datasets` only when `dry_run=False` so validation works cleanly on CPU.
    """
    records = pairs_to_records(pairs, flatten_metadata=True)
    summary: dict[str, Any] = {
        "repo_id": repo_id,
        "split": split,
        "n_records": len(records),
        "tasks": sorted({str(r["task"]) for r in records}),
        "dry_run": dry_run,
        "pushed": False,
    }
    if dry_run:
        return summary

    try:
        from datasets import Dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace Hub export requires the `datasets` package. "
            "Install with: pip install 'cot-faithfulness[models]'"
        ) from exc

    dataset = Dataset.from_list(records)
    dataset.push_to_hub(repo_id, split=split, private=private, token=token)
    summary["pushed"] = True
    return summary
