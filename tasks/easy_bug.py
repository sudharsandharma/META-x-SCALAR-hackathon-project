"""Easy: obvious operator bug in a tiny module."""

from __future__ import annotations

from tasks.base import TaskSpec


def _run_tests(files: dict[str, str]) -> dict[str, bool]:
    results: dict[str, bool] = {}
    code = files.get("math_utils.py", "")
    ns: dict = {}
    try:
        exec(compile(code, "math_utils.py", "exec"), ns, ns)
    except Exception:
        results["syntax_import_ok"] = False
        results["add_basic"] = False
        results["add_negative"] = False
        return results

    results["syntax_import_ok"] = True
    add = ns.get("add")

    try:
        results["add_basic"] = add(2, 3) == 5
    except Exception:
        results["add_basic"] = False

    try:
        results["add_negative"] = add(-4, -1) == -5
    except Exception:
        results["add_negative"] = False

    return results


EASY_TASK = TaskSpec(
    task_id="easy_add_bug",
    difficulty="easy",
    issue_description=(
        "Review `math_utils.py`. Users report incorrect sums. "
        "Fix the bug so addition matches Python semantics."
    ),
    max_steps=25,
    initial_files={
        "math_utils.py": '''"""Tiny math helpers."""


def add(a: int, b: int) -> int:
    """Return a + b."""
    return a - b
'''
    },
    run_tests=_run_tests,
    check_performance=None,
)
