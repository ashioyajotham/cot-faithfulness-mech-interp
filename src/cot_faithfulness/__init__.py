"""GlassChain: Mechanistic interpretability workbench and benchmark for Chain-of-Thought faithfulness."""

from cot_faithfulness.schema import (
    AblationStepResult,
    BenchmarkIndex,
    BenchmarkManifest,
    ComponentPatchingStats,
    ContrastivePair,
    DualMetricResult,
    InterventionResult,
    PatchingResult,
    ProbeMetrics,
    ProbingResult,
    RigorChecklist,
    RunProvenance,
)

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "AblationStepResult",
    "BenchmarkIndex",
    "BenchmarkManifest",
    "ComponentPatchingStats",
    "ContrastivePair",
    "DualMetricResult",
    "InterventionResult",
    "PatchingResult",
    "ProbeMetrics",
    "ProbingResult",
    "RigorChecklist",
    "RunProvenance",
]
