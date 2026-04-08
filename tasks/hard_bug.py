"""
Hard: hidden edge cases (duplicates, negatives) plus a deterministic performance constraint.

Performance is checked without wall-clock timing: we forbid a known-bad nested scan
pattern for duplicate removal while requiring O(n)-friendly behavior via set usage.
"""

from __future__ import annotations

from tasks.base import TaskSpec


def _run_tests(files: dict[str, str]) -> dict[str, bool]:
    results: dict[str, bool] = {}
    code = files.get("data.py", "")
    ns: dict = {}
    try:
        exec(compile(code, "data.py", "exec"), ns, ns)
    except Exception:
        for name in (
            "syntax_import_ok",
            "unique_sorted_basic",
            "unique_sorted_empty",
            "unique_sorted_duplicates",
            "unique_sorted_negatives",
            "unique_sorted_stable_order",
            "hidden_all_same",
            "hidden_mixed_zeros",
        ):
            results[name] = False
        return results

    results["syntax_import_ok"] = True
    unique_sorted = ns.get("unique_sorted")

    def us(values):
        return unique_sorted(list(values))

    try:
        results["unique_sorted_basic"] = us([3, 1, 2]) == [1, 2, 3]
    except Exception:
        results["unique_sorted_basic"] = False

    try:
        results["unique_sorted_empty"] = us([]) == []
    except Exception:
        results["unique_sorted_empty"] = False

    try:
        results["unique_sorted_duplicates"] = us([2, 2, 1, 1, 3]) == [1, 2, 3]
    except Exception:
        results["unique_sorted_duplicates"] = False

    try:
        results["unique_sorted_negatives"] = us([0, -1, -1, 2]) == [-1, 0, 2]
    except Exception:
        results["unique_sorted_negatives"] = False

    try:
        results["unique_sorted_stable_order"] = us([10, 9, 8]) == [8, 9, 10]
    except Exception:
        results["unique_sorted_stable_order"] = False

    # Hidden-style edge cases (still deterministic)
    try:
        results["hidden_all_same"] = us([5, 5, 5, 5]) == [5]
    except Exception:
        results["hidden_all_same"] = False

    try:
        results["hidden_mixed_zeros"] = us([0, 0, -0.0, 1]) == [0.0, 1]
    except Exception:
        results["hidden_mixed_zeros"] = False

    return results


def _check_performance(files: dict[str, str]) -> bool:
    """
    Deterministic performance rubric (no wall-clock):

    - Require set-based deduplication (`set(` must appear).
    - Forbid the original O(n^2) list membership pattern `not in out`.
    """
    code = files.get("data.py", "")
    if "set(" not in code:
        return False
    compact = "".join(code.split())
    if "notinout" in compact:
        return False
    return True


HARD_TASK = TaskSpec(
    task_id="hard_unique_sorted",
    difficulty="hard",
    issue_description=(
        "Fix `data.py`. `unique_sorted` must return sorted unique values. "
        "It fails on duplicates and ordering edge cases. "
        "Performance: use a set-based approach; avoid nested loops over the full list "
        "to deduplicate (O(n^2) scans are not acceptable)."
    ),
    max_steps=55,
    initial_files={
        "data.py": '''"""List processing utilities."""


def unique_sorted(values: list[int | float]) -> list[int | float]:
    """Return sorted unique values (buggy: dedupes but forgets to sort)."""
    out: list[int | float] = []
    for v in values:
        if v not in out:
            out.append(v)
    return out
'''
    },
    run_tests=_run_tests,
    check_performance=_check_performance,
)
