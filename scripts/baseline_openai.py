#!/usr/bin/env python3
"""
Baseline agent using the OpenAI API (chat completions).

Reproducibility:
  - Uses temperature=0 and fixed top_p=1
  - Tasks and graders are fully deterministic; only model outputs vary

Requires:
  export OPENAI_API_KEY=...
  optional: OPENAI_MODEL (default: gpt-4o-mini)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from openai import OpenAI

from env.environment import CodeReviewEnvironment
from env.models import Action
from tasks.registry import list_task_ids


SYSTEM_PROMPT = """You are fixing bugs in a small Python codebase inside a simulated review environment.
You must respond with a single JSON object only (no markdown), shape:
{"action_type":"edit"|"run_tests"|"submit","file_name":string|null,"new_code":string|null}

Rules:
- For "edit", include file_name and full new file contents as new_code.
- For "run_tests" or "submit", set file_name and new_code to null.
- Prefer running tests after substantive edits.
- When tests are sufficient, call submit.
"""


def _parse_action(raw: str) -> Action:
    data = json.loads(raw)
    return Action(
        action_type=data["action_type"],
        file_name=data.get("file_name"),
        new_code=data.get("new_code"),
    )


def run_episode(client: OpenAI, model: str, task_id: str, max_llm_calls: int) -> dict:
    env = CodeReviewEnvironment(default_task_id=task_id)
    obs = env.reset(task_id=task_id)
    transcript: list[dict] = []
    final_reward = 0.0
    done = False

    for i in range(max_llm_calls):
        if done:
            break
        user_payload = {
            "task_id": task_id,
            "observation": {
                "files": obs.files,
                "issue_description": obs.issue_description,
                "test_results": obs.test_results,
                "step_count": obs.step_count,
            },
            "instruction": "Choose the next action as JSON.",
        }
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            top_p=1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, indent=2)},
            ],
        )
        content = (resp.choices[0].message.content or "").strip()
        transcript.append({"turn": i, "assistant": content})
        try:
            action = _parse_action(content)
        except Exception as exc:
            transcript.append({"turn": i, "parse_error": str(exc)})
            break
        obs, reward, done = env.step(action)
        final_reward = reward.value
        transcript.append(
            {"turn": i, "reward": reward.value, "done": done, "components": reward.components}
        )

    return {
        "task_id": task_id,
        "final_reward": final_reward,
        "done": done,
        "state": env.state(),
        "transcript": transcript,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAI baseline for CodeReviewEnv")
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        help="Chat model name (default: env OPENAI_MODEL or gpt-4o-mini)",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=12,
        help="Max LLM calls per task (episode may also end earlier)",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional path to write JSON results",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is not set.", file=sys.stderr)
        return 2

    client = OpenAI(api_key=api_key)
    results = []
    for task_id in sorted(list_task_ids()):
        results.append(run_episode(client, args.model, task_id, args.max_calls))

    text = json.dumps({"tasks": results}, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
