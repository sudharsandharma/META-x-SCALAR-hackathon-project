# CodeReviewEnv

An **OpenEnv-compatible code review environment** where agents fix buggy code by editing files, running tests, and submitting solutions.

Simulates a real developer workflow: **debug → validate → submit**.

This environment models real-world developer workflows such as debugging, testing, and code validation.

---

## Quick Start

```bash
cd CodeReviewEnv
python -m venv .venv
.venv\Scripts\activate   # Windows
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt

python -m pytest -q
python main.py demo
```

---

## Environment API

| Method | Description |
|--------|-------------|
| `reset()` | start task |
| `step(action)` | edit / test / submit |
| `state()` | full snapshot |

Implements required OpenEnv interface: `reset()`, `step()`, `state()` with typed models.

---

## Tasks

| Task | Difficulty |
|------|-----------|
| `easy_add_bug` | Easy |
| `medium_mean_bug` | Medium |
| `hard_unique_sorted` | Hard |

---

## Rewards

- Dense: test pass improvements + regression penalty  
- Terminal: correctness + efficiency + performance  

All rewards are in `[0.0, 1.0]`

---

## Docker

```bash
docker build -t codereview-env .
docker run --rm codereview-env
```

---

## Inference (Required)

Evaluation expects an `inference.py` script using the OpenAI client.

### Environment Variables

- `API_BASE_URL=...`
- `MODEL_NAME=...`
- `HF_TOKEN=...`

### Required Output Format

```
[START] task=<task> env=<env> model=<model>
[STEP] step=<n> action=<action> reward=<0.00> done=<true|false> error=<msg|null>
[END] success=<true|false> steps=<n> score=<score> rewards=<...>
```

The script should call the environment via `reset()` and `step()` and emit logs in the format above.

---

## Notes

- Fully deterministic  
- In-memory execution (no filesystem side-effects)  
- OpenEnv compliant  
