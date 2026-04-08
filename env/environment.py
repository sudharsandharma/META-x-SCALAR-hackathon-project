"""
Code review environment: edits, test runs, submit — with persistent in-memory state.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional

from graders.dense import compute_dense_reward, compute_submit_reward
from env.models import Action, Observation, Reward
from tasks.base import TaskSpec
from tasks.registry import TASK_REGISTRY, get_task, list_task_ids


@dataclass
class EnvState:
    task_id: str
    difficulty: str
    files: dict[str, str] = field(default_factory=dict)
    issue_description: str = ""
    test_results: dict[str, bool] = field(default_factory=dict)
    previous_test_results: dict[str, bool] = field(default_factory=dict)
    step_count: int = 0
    max_steps: int = 0
    done: bool = False
    last_message: str = ""
    last_reward: float = 0.0
    performance_ok: bool = True


class CodeReviewEnvironment:
    def __init__(self, default_task_id: Optional[str] = None) -> None:
        ids = list_task_ids()
        self._default_task_id = default_task_id or ids[0]
        self._task: TaskSpec = get_task(self._default_task_id)
        self._internal = self._fresh_internal(self._task)

    def _fresh_internal(self, task: TaskSpec) -> EnvState:
        return EnvState(
            task_id=task.task_id,
            difficulty=task.difficulty,
            files=copy.deepcopy(task.initial_files),
            issue_description=task.issue_description,
            test_results={},
            previous_test_results={},
            step_count=0,
            max_steps=task.max_steps,
            done=False,
            last_message="Episode started.",
            last_reward=0.0,
            performance_ok=True,
        )

    def reset(
        self,
        *,
        task_id: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Observation:
        _ = seed
        tid = task_id or self._default_task_id
        self._task = get_task(tid)
        self._internal = self._fresh_internal(self._task)
        return self._observation()

    def state(self) -> dict[str, Any]:
        s = self._internal
        return {
            "task_id": s.task_id,
            "difficulty": s.difficulty,
            "files": copy.deepcopy(s.files),
            "issue_description": s.issue_description,
            "test_results": dict(s.test_results),
            "previous_test_results": dict(s.previous_test_results),
            "step_count": s.step_count,
            "max_steps": s.max_steps,
            "done": s.done,
            "last_message": s.last_message,
            "last_reward": s.last_reward,
            "performance_ok": s.performance_ok,
            "available_tasks": sorted(TASK_REGISTRY.keys()),
        }

    def _observation(self) -> Observation:
        s = self._internal
        return Observation(
            files=copy.deepcopy(s.files),
            issue_description=s.issue_description,
            test_results=dict(s.test_results),
            step_count=s.step_count,
        )

    def _terminate_if_max_steps(self) -> bool:
        if self._internal.step_count >= self._internal.max_steps:
            self._internal.done = True
            self._internal.last_message = "Episode ended: max steps reached."
            return True
        return False

    def step(self, action: Action) -> tuple[Observation, Reward, bool]:
        if self._internal.done:
            obs = self._observation()
            return obs, Reward(value=0.0, components={"terminal": 1.0}), True

        self._internal.step_count += 1
        reward_val = 0.0
        components: dict[str, float] = {}
        done = False

        at = action.action_type

        if at == "edit":
            reward_val, components = self._handle_edit(action)

        elif at == "run_tests":
            reward_val, components = self._handle_run_tests()

        elif at == "submit":
            reward_val, components, done = self._handle_submit()

        else:
            self._internal.last_message = f"Unknown action_type={at!r}"
            reward_val = -0.2
            components = {"invalid_action": 1.0}

        # Step penalty
        # Step penalty (do NOT penalize submit)
        if at != "submit":
            reward_val -= 0.01

        # Max step termination
        if self._terminate_if_max_steps():
            done = True
            reward_val -= 0.2
            components["max_steps_penalty"] = 1.0
            if not self._internal.last_message.startswith("Episode ended"):
                self._internal.last_message = "Max steps reached after action."

        # Clamp reward
        reward_val = max(0.0, min(reward_val, 1.0))

        self._internal.last_reward = reward_val

        obs = self._observation()
        return obs, Reward(value=reward_val, components=components), done or self._internal.done

    def _handle_edit(self, action: Action) -> tuple[float, dict[str, float]]:
        name = action.file_name

        if not name or name not in self._internal.files:
            self._internal.last_message = f"Invalid file: {name!r}"
            return -0.1, {"invalid_action": 1.0}

        code = action.new_code
        if not code:
            self._internal.last_message = "No code provided."
            return -0.1, {"invalid_action": 1.0}

        self._internal.files[name] = code
        self._internal.last_message = f"Updated {name}."

        return compute_dense_reward(
            action_type="edit",
            test_results=self._internal.test_results,
            previous_test_results=self._internal.previous_test_results,
            step_count=self._internal.step_count,
            max_steps=self._internal.max_steps,
        )

    def _handle_run_tests(self) -> tuple[float, dict[str, float]]:
        self._internal.previous_test_results = dict(self._internal.test_results)

        results = self._task.run_tests(self._internal.files)
        self._internal.test_results = dict(results)

        self._internal.last_message = "Tests executed."

        return compute_dense_reward(
            action_type="run_tests",
            test_results=self._internal.test_results,
            previous_test_results=self._internal.previous_test_results,
            step_count=self._internal.step_count,
            max_steps=self._internal.max_steps,
        )

    def _handle_submit(self) -> tuple[float, dict[str, float], bool]:
        self._internal.previous_test_results = dict(self._internal.test_results)
        self._internal.test_results = dict(self._task.run_tests(self._internal.files))

        perf_ok = True
        if self._task.check_performance is not None:
            perf_ok = bool(self._task.check_performance(self._internal.files))

        self._internal.performance_ok = perf_ok

        reward_val, components = compute_submit_reward(
            test_results=self._internal.test_results,
            step_count=self._internal.step_count,
            max_steps=self._internal.max_steps,
            performance_ok=perf_ok,
        )

        if sum(self._internal.test_results.values()) == 0:
            reward_val -= 0.2
            components["bad_submit"] = 1.0

        self._internal.done = True
        self._internal.last_message = "Submitted."

        return reward_val, components, True