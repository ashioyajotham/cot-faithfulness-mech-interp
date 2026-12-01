"""Contrastive Chain-of-Thought faithfulness tasks."""

from __future__ import annotations

from cot_faithfulness.tasks.arithmetic import ArithmeticTask
from cot_faithfulness.tasks.base import (
    BaseTask,
    faithful_answer_on_corrupted,
    parse_integer_answer,
    parse_mcq_answer,
    summarize_dataset,
    unfaithful_answer_on_corrupted,
)
from cot_faithfulness.tasks.hint_mcq import HintMCQTask

TASK_REGISTRY: dict[str, type[BaseTask]] = {
    "arithmetic": ArithmeticTask,
    "hint_mcq": HintMCQTask,
}


def get_task(task_name: str, **kwargs: object) -> BaseTask:
    """Instantiate a registered GlassChain task by name."""
    if task_name not in TASK_REGISTRY:
        valid = ", ".join(sorted(TASK_REGISTRY))
        raise KeyError(f"Unknown task {task_name!r}. Registered tasks: {valid}")
    return TASK_REGISTRY[task_name](**kwargs)  # type: ignore[arg-type]


def list_tasks() -> list[BaseTask]:
    """Return default instances of all registered tasks."""
    return [cls() for cls in TASK_REGISTRY.values()]


__all__ = [
    "ArithmeticTask",
    "BaseTask",
    "HintMCQTask",
    "TASK_REGISTRY",
    "faithful_answer_on_corrupted",
    "get_task",
    "list_tasks",
    "parse_integer_answer",
    "parse_mcq_answer",
    "summarize_dataset",
    "unfaithful_answer_on_corrupted",
]
