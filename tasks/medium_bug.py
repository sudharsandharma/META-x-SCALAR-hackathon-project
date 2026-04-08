"""Medium: wrong empty-list handling and off-by-one in mean."""

from __future__ import annotations

from tasks.base import TaskSpec


def _run_tests(files: dict[str, str]) -> dict[str, bool]:
    results: dict[str, bool] = {}
    code = files.get("stats.py", "")
    ns: dict = {}
    try:
        exec(compile(code, "stats.py", "exec"), ns, ns)
    except Exception:
        for name in (
            "syntax_import_ok",
            "mean_simple",
            "mean_empty_returns_none",
            "mean_single",
            "mean_floats",
        ):
            results[name] = False
        return results

    results["syntax_import_ok"] = True
    mean = ns.get("mean")

    try:
        results["mean_simple"] = mean([2.0, 4.0, 6.0]) == 4.0
    except Exception:
        results["mean_simple"] = False

    try:
        results["mean_empty_returns_none"] = mean([]) is None
    except Exception:
        results["mean_empty_returns_none"] = False

    try:
        results["mean_single"] = mean([7.0]) == 7.0
    except Exception:
        results["mean_single"] = False

    try:
        results["mean_floats"] = abs(mean([0.1, 0.2]) - 0.15) < 1e-9
    except Exception:
        results["mean_floats"] = False

    return results


MEDIUM_TASK = TaskSpec(
    task_id="medium_mean_bug",
    difficulty="medium",
    issue_description=(
        "Fix `stats.py`. QA found wrong averages and crashes on empty input. "
        "Requirements: for an empty list return None; otherwise return the arithmetic mean. "
        "Do not raise on []."
    ),
    max_steps=40,
    initial_files={
        "stats.py": '''"""Basic statistics."""


def mean(values: list[float]) -> float:
    """Arithmetic mean; buggy implementation."""
    total = 0.0
    for x in values:
        total += x
    # Off-by-one in divisor and wrong empty handling
    if len(values) == 0:
        return 0.0
    return total / (len(values) - 1)
'''
    },
    run_tests=_run_tests,
    check_performance=None,
)
