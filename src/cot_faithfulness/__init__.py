"""GlassChain: Mechanistic interpretability library, CLI, and benchmark for Chain-of-Thought faithfulness."""

from __future__ import annotations

from cot_faithfulness._version import __version__
from cot_faithfulness.banner import maybe_print_banner, render_banner
from cot_faithfulness.models import (
    MODEL_REGISTRY,
    ModelBackend,
    ModelSpec,
    TransformerLensBackend,
    get_model_spec,
    list_model_specs,
)
from cot_faithfulness.schema import (
    SCHEMA_VERSION,
    AblationStepResult,
    BenchmarkIndex,
    BenchmarkManifest,
    ComponentPatchingStats,
    ContrastivePair,
    DatasetSummary,
    DualMetricResult,
    InterventionResult,
    PatchingResult,
    ProbeMetrics,
    ProbingResult,
    RigorChecklist,
    RunProvenance,
    SampleTrace,
)
from cot_faithfulness.tasks import get_task, list_tasks

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "MODEL_REGISTRY",
    "ModelBackend",
    "ModelSpec",
    "TransformerLensBackend",
    "get_model_spec",
    "list_model_specs",
    "get_task",
    "list_tasks",
    "maybe_print_banner",
    "render_banner",
    "AblationStepResult",
    "BenchmarkIndex",
    "BenchmarkManifest",
    "ComponentPatchingStats",
    "ContrastivePair",
    "DatasetSummary",
    "DualMetricResult",
    "InterventionResult",
    "PatchingResult",
    "ProbeMetrics",
    "ProbingResult",
    "RigorChecklist",
    "RunProvenance",
    "SampleTrace",
]
