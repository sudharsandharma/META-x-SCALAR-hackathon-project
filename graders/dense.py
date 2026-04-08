"""
Dense and terminal rewards in [0.0, 1.0].

All logic is deterministic: no randomness, only counts and ratios from test dicts.
"""

from __future__ import annotations


def _pass_rate(results: dict[str, bool]) -> float:
    if not results:
        return 0.0
    passed = sum(1 for v in results.values() if v)
    return passed / len(results)


def _regression_count(
    before: dict[str, bool], after: dict[str, bool]
) -> int:
    """Count tests that were True before and False after."""
    keys = set(before) | set(after)
    n = 0
    for k in keys:
        if before.get(k) is True and after.get(k) is False:
            n += 1
    return n


def compute_dense_reward(
    *,
    action_type: str,
    test_results: dict[str, bool],
    previous_test_results: dict[str, bool],
    step_count: int,
    max_steps: int,
) -> tuple[float, dict[str, float]]:

    components: dict[str, float] = {}

    if action_type == "run_tests":
        rate = _pass_rate(test_results)
        regressions = _regression_count(previous_test_results, test_results)
        step_frac = min(1.0, step_count / max(max_steps, 1))

        pass_component = 0.6 * rate
        reg_component = min(0.35, 0.1 * regressions)
        step_component = 0.15 * step_frac

        raw = pass_component - reg_component - step_component
        value = max(0.0, min(1.0, raw + 0.05))

        components = {
            "pass_rate": rate,
            "regressions": float(regressions),
            "step_fraction": step_frac,
        }
        return value, components

    if action_type == "edit":
        step_frac = min(1.0, step_count / max(max_steps, 1))
        value = max(0.02, 0.1 - 0.08 * step_frac)
        return value, {"step_fraction": step_frac}

    return 0.0, {}


def compute_submit_reward(
    *,
    test_results: dict[str, bool],
    step_count: int,
    max_steps: int,
    performance_ok: bool,
) -> tuple[float, dict[str, float]]:

    rate = _pass_rate(test_results)
    step_frac = min(1.0, step_count / max(max_steps, 1))
    efficiency = 1.0 - step_frac

    correctness = 0.72 * rate
    speed = 0.18 * efficiency
    perf = 0.10 * (1.0 if performance_ok else 0.0)

    value = correctness + speed + perf
    value = max(0.0, min(1.0, value))

    components = {
        "pass_rate": rate,
        "correctness_component": correctness,
        "efficiency_component": speed,
        "performance_component": perf,
    }

    return value, components
