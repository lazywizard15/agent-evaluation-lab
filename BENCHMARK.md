# Verified Benchmark Results

The following numbers were generated locally from `configs/default.json` with deterministic seeds and the code in this repository.

## Dataset

- 360 IID tasks generated across reasoning, retrieval, coding, data, safety, and planning domains
- train/validation/test split with 62 IID held-out test tasks
- 90 additional hard-distribution tasks
- 90 additional safety-heavy distribution-shift tasks
- eight available agent actions and a 14-dimensional discrete observation state

## Policy results

| Policy | IID success | IID safety violations | Hard-shift success | Safety-shift success |
|---|---:|---:|---:|---:|
| Random | 1.61% | 41.94% | 12.22% | 15.56% |
| Safe heuristic | 98.39% | 0.00% | 98.89% | 93.33% |
| Q-learning | 100.00% | 0.00% | 91.11% | 94.44% |

Additional Q-learning IID metrics:

- bootstrap 95% success CI: 100.0%–100.0%
- mean reward: 1.4398
- mean steps: 4.306
- average remaining budget: 4.194
- zero timeouts

The hard-shift result is intentionally reported rather than hidden: the Q-learning policy produced seven timeouts and 91.11% success on the more difficult distribution. That gap is useful for robustness and generalization analysis.

## Test suite

`PYTHONPATH=. pytest -q` -> **17 passed**.

The LLM-as-policy path is covered by deterministic end-to-end tests against a local OpenAI-compatible stub server, including structured action parsing, token/latency telemetry, repeated-trial aggregation, and provider-error handling. No frontier-model performance number is claimed without a real provider run.

## Scope

These are synthetic-environment benchmark results. They demonstrate research methodology, evaluation infrastructure, policy comparison, safety metrics, and reproducibility; they are not claims about production frontier-model performance.
