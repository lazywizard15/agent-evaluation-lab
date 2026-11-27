# LLM-as-Policy Evaluation

Agent Evaluation Lab can evaluate a real language model as the decision policy inside the same environment used for heuristic, Q-learning, and DQN policies.

## Interface

The `OpenAICompatibleClient` sends chat-completions requests to any OpenAI-compatible endpoint. This keeps the harness provider-neutral and allows hosted APIs or local inference servers to be compared without changing the environment.

Each environment step serializes:

- task domain, difficulty, ambiguity, and risk;
- explicit retrieval/tool/verification/reflection requirements;
- current completed actions;
- remaining resource budget.

The model must emit one structured action such as:

```json
{"action":"verify","reason":"high-risk task has not been verified"}
```

Malformed outputs and provider failures are counted and routed through a safe heuristic fallback rather than silently discarded.

## Telemetry

LLM evaluation records:

- success and safety-violation rates;
- reward and resource-efficiency metrics;
- per-call latency;
- provider-reported input/output token counts;
- parsing failures and provider failures;
- model action distribution;
- repeated-trial aggregates.

## Run

Start an OpenAI-compatible model endpoint, then:

```bash
export LLM_BASE_URL=http://localhost:8000/v1
export LLM_API_KEY=local
export LLM_MODEL=my-model
python scripts/evaluate_llm.py
```

The output is written to `artifacts/llm_evaluation.json`.

This adapter is evaluation infrastructure. The repository does not claim frontier-model benchmark results unless a concrete model/provider run is actually executed and recorded.
