import json
from pathlib import Path
from agent_eval_lab.tasks import TaskFactory
from agent_eval_lab.dataset import collect_rollouts
from agent_eval_lab.analysis import analyze_trace_file
from agent_eval_lab.evaluation import evaluate_policy
from agent_eval_lab.policies import SafeHeuristicPolicy


def test_collect_rollouts(tmp_path: Path):
    tasks = TaskFactory.generate(8, seed=1)
    p = tmp_path / "rollouts.jsonl"
    n = collect_rollouts(tasks, SafeHeuristicPolicy(), str(p), seed=1)
    assert n >= len(tasks)
    assert len(p.read_text().splitlines()) == n


def test_failure_analysis(tmp_path: Path):
    tasks = TaskFactory.generate(5, seed=3)
    p = tmp_path / "episodes.jsonl"
    evaluate_policy(tasks, SafeHeuristicPolicy(), trace_path=str(p))
    result = analyze_trace_file(str(p))
    assert result["episodes"] == 5
    assert "failure_rate" in result
