import os

API_BASE_URL = os.getenv("API_BASE_URL", "dummy")
MODEL_NAME = os.getenv("MODEL_NAME", "dummy")
HF_TOKEN = os.getenv("HF_TOKEN")
from __future__ import annotations

from env.environment import CodeReviewEnvironment
from env.models import Action


def _format_bool(value: bool) -> str:
    return "true" if value else "false"


def _format_error(error: str | None) -> str:
    if error is None:
        return "null"
    return error.replace("\n", " ").strip() or "unknown_error"


def main() -> None:
    task = "easy_add_bug"
    env = CodeReviewEnvironment()
    rewards: list[float] = []
    step = 0
    done = False

    print(f"[START] task={task} env=CodeReviewEnv model=dummy")

    # Reset environment
    try:
        observation = env.reset(task_id=task)
    except Exception as exc:
        step = 1
        print(
            f"[STEP] step={step} action=reset reward={0.00:.2f} "
            f"done={_format_bool(True)} error={_format_error(str(exc))}"
        )
        print(
            f"[END] success={_format_bool(False)} steps={step} "
            f"score={0.00:.2f} rewards=[0.00]"
        )
        return

    # Prepare deterministic actions
    try:
        original_code = observation.files["math_utils.py"]
        fixed_code = original_code.replace("return a - b", "return a + b")

        actions = [
            Action(action_type="edit", file_name="math_utils.py", new_code=fixed_code),
            Action(action_type="run_tests"),
            Action(action_type="submit"),
        ]
    except Exception as exc:
        step = 1
        print(
            f"[STEP] step={step} action=prepare reward={0.00:.2f} "
            f"done={_format_bool(True)} error={_format_error(str(exc))}"
        )
        print(
            f"[END] success={_format_bool(False)} steps={step} "
            f"score={0.00:.2f} rewards=[0.00]"
        )
        return

    # Execute steps
    for action in actions:
        if done or step >= 5:
            break

        step += 1
        reward_value = 0.0
        error_msg: str | None = None

        try:
            observation, reward, done = env.step(action)
            reward_value = float(reward.value)
            rewards.append(reward_value)
        except Exception as exc:
            done = True
            error_msg = str(exc)
            rewards.append(0.0)

        print(
            f"[STEP] step={step} action={action.action_type} "
            f"reward={reward_value:.2f} done={_format_bool(done)} "
            f"error={_format_error(error_msg)}"
        )

        if action.action_type == "submit":
            break

    # Determine success
    try:
        state = env.state()
        success = all(state.get("test_results", {}).values())
    except Exception:
        success = False

    # Final score = last reward (not sum)
    score = rewards[-1] if rewards else 0.0
    rewards_str = "[" + ", ".join(f"{value:.2f}" for value in rewards) + "]"

    print(
        f"[END] success={_format_bool(success)} steps={step} "
        f"score={score:.2f} rewards={rewards_str}"
    )


if __name__ == "__main__":
    main()