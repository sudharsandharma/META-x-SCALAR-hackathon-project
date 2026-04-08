"""Maps task ids to TaskSpec instances."""

from __future__ import annotations

from tasks.base import TaskSpec
from tasks.easy_bug import EASY_TASK
from tasks.hard_bug import HARD_TASK
from tasks.medium_bug import MEDIUM_TASK

TASK_REGISTRY: dict[str, TaskSpec] = {
    EASY_TASK.task_id: EASY_TASK,
    MEDIUM_TASK.task_id: MEDIUM_TASK,
    HARD_TASK.task_id: HARD_TASK,
}


def get_task(task_id: str) -> TaskSpec:
    if task_id not in TASK_REGISTRY:
        raise KeyError(f"Unknown task_id={task_id!r}")
    return TASK_REGISTRY[task_id]


def list_task_ids() -> list[str]:
    return list(TASK_REGISTRY.keys())
