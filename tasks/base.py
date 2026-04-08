"""Shared task types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal


Difficulty = Literal["easy", "medium", "hard"]


@dataclass(frozen=True)
class TaskSpec:
    """Static task definition loaded at reset."""

    task_id: str
    difficulty: Difficulty
    issue_description: str
    initial_files: dict[str, str]
    max_steps: int
    # Deterministic: (files) -> {test_name: passed}
    run_tests: Callable[[dict[str, str]], dict[str, bool]]
    # Hard tasks: optional performance check on final files (deterministic)
    check_performance: Callable[[dict[str, str]], bool] | None = None
