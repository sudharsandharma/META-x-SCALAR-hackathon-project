#!/usr/bin/env python3
"""
Entry point: run a short demo episode or print environment metadata.

Usage:
  python main.py demo
  python main.py info
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow `python main.py` from project root without installation
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from env.environment import CodeReviewEnvironment
from env.models import Action
from tasks.registry import list_task_ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CodeReviewEnv CLI")
    parser.add_argument(
        "command",
        nargs="?",
        default="info",
        choices=["info", "demo"],
        help="info: print tasks; demo: one scripted episode on the easy task",
    )
    args = parser.parse_args(argv)

    if args.command == "info":
        print("CodeReviewEnv")
        print("tasks:", ", ".join(sorted(list_task_ids())))
        return 0

    env = CodeReviewEnvironment(default_task_id=sorted(list_task_ids())[0])
    obs = env.reset()
    # Scripted fix for smoke demo
    fixed = obs.files["math_utils.py"].replace("return a - b", "return a + b")
    env.step(
        Action(action_type="edit", file_name="math_utils.py", new_code=fixed)
    )
    env.step(Action(action_type="run_tests"))
    _, reward, done = env.step(Action(action_type="submit"))
    print(json.dumps({"demo_reward": reward.value, "done": done}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
