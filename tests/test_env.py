"""Unit tests for CodeReviewEnvironment and graders."""

from __future__ import annotations

import pytest

from env.environment import CodeReviewEnvironment
from env.models import Action
from tasks.easy_bug import EASY_TASK
from tasks.registry import list_task_ids


def test_reset_and_observation_shape():
    env = CodeReviewEnvironment()
    obs = env.reset(task_id="easy_add_bug")
    assert set(obs.files.keys()) == {"math_utils.py"}
    assert obs.issue_description
    assert obs.test_results == {}
    assert obs.step_count == 0


def test_edit_unknown_file_no_crash_low_reward():
    env = CodeReviewEnvironment()
    env.reset(task_id="easy_add_bug")
    obs, reward, done = env.step(
        Action(action_type="edit", file_name="missing.py", new_code="x=1")
    )
    assert not done
    assert reward.value == 0.0
    assert "missing.py" not in obs.files


def test_run_tests_then_submit_easy():
    env = CodeReviewEnvironment()
    env.reset(task_id="easy_add_bug")
    fixed = EASY_TASK.initial_files["math_utils.py"].replace(
        "return a - b", "return a + b"
    )
    env.step(Action(action_type="edit", file_name="math_utils.py", new_code=fixed))
    env.step(Action(action_type="run_tests"))
    obs, reward, done = env.step(Action(action_type="submit"))
    assert done
    assert all(obs.test_results.values())
    # Submit mixes correctness (72%), efficiency (18%), performance (10% on non-hard)
    expected = 0.72 * 1.0 + 0.18 * (1.0 - 3.0 / 25.0) + 0.10 * 1.0
    assert reward.value == pytest.approx(expected, abs=1e-9)


def test_reward_bounds_all_tasks():
    for tid in list_task_ids():
        env = CodeReviewEnvironment()
        env.reset(task_id=tid)
        _, r_edit, _ = env.step(
            Action(action_type="edit", file_name=next(iter(env.state()["files"])), new_code="# touch")
        )
        assert 0.0 <= r_edit.value <= 1.0
        env.reset(task_id=tid)
        _, r_tests, _ = env.step(Action(action_type="run_tests"))
        assert 0.0 <= r_tests.value <= 1.0


def test_state_is_deterministic_snapshot():
    env = CodeReviewEnvironment()
    env.reset(task_id="medium_mean_bug")
    s1 = env.state()
    s2 = env.state()
    assert s1 == s2
    # Mutating returned dict must not affect internal store
    s1["files"]["stats.py"] = "corrupt"
    s3 = env.state()
    assert s3["files"] != s1["files"]


def test_regression_penalty_reduces_run_test_reward():
    env = CodeReviewEnvironment()
    env.reset(task_id="easy_add_bug")
    fixed = EASY_TASK.initial_files["math_utils.py"].replace(
        "return a - b", "return a + b"
    )
    env.step(Action(action_type="edit", file_name="math_utils.py", new_code=fixed))
    _, good, _ = env.step(Action(action_type="run_tests"))
    # Break the code
    bad = fixed.replace("return a + b", "return a - b")
    env.step(Action(action_type="edit", file_name="math_utils.py", new_code=bad))
    _, bad_run, _ = env.step(Action(action_type="run_tests"))
    assert bad_run.value < good.value


def test_hard_performance_gate():
    env = CodeReviewEnvironment()
    env.reset(task_id="hard_unique_sorted")
    # Functionally fine for these tests but fails the deterministic perf rubric (no set)
    code = '''"""List processing utilities."""


def unique_sorted(values: list[int | float]) -> list[int | float]:
    out: list[int | float] = []
    for v in values:
        if v not in out:
            out.append(v)
    out.sort()
    return out
'''
    env.step(Action(action_type="edit", file_name="data.py", new_code=code))
    env.step(Action(action_type="run_tests"))
    _, reward, done = env.step(Action(action_type="submit"))
    assert done
    assert reward.value < 0.99  # performance component zero


def test_max_steps_ends_episode():
    env = CodeReviewEnvironment()
    env.reset(task_id="easy_add_bug")
    max_steps = env.state()["max_steps"]
    done = False
    for _ in range(max_steps + 2):
        obs, _, done = env.step(Action(action_type="run_tests"))
        if done:
            break
    assert done
