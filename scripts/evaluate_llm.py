from __future__ import annotations
import json
import os
from pathlib import Path

from agent_eval_lab.llm import OpenAICompatibleClient, LLMPolicy, evaluate_llm_trials
from agent_eval_lab.tasks import TaskFactory

config = json.loads(Path("configs/llm.json").read_text())
api_key = os.getenv("LLM_API_KEY", "local")
base_url = os.getenv("LLM_BASE_URL", config["base_url"])
model = os.getenv("LLM_MODEL", config["model"])

tasks = TaskFactory.generate(config["tasks"], seed=config["seed"])

def factory() -> LLMPolicy:
    client = OpenAICompatibleClient(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=config.get("temperature", 0.0),
        max_tokens=config.get("max_tokens", 96),
    )
    return LLMPolicy(client)

result = evaluate_llm_trials(tasks, factory, trials=config.get("trials", 3), seed=config["seed"])
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/llm_evaluation.json").write_text(json.dumps(result, indent=2))
print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))
