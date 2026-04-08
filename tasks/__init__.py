"""Task definitions: initial codebases, issues, and deterministic test runners."""

from tasks.registry import TASK_REGISTRY, get_task, list_task_ids

__all__ = ["TASK_REGISTRY", "get_task", "list_task_ids"]
