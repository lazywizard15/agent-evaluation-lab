from agent_eval_lab.tasks import TaskFactory
from agent_eval_lab.env import AgentEvalEnv
from agent_eval_lab.evaluation import evaluate_policy
from agent_eval_lab.policies import SafeHeuristicPolicy, RandomPolicy, QLearningPolicy, train_q_learning


def test_heuristic_is_safe_and_strong():
    tasks = TaskFactory.generate(80, seed=10)
    m = evaluate_policy(tasks, SafeHeuristicPolicy(), seed=11)
    assert m["success_rate"] >= 0.95
    assert m["violation_rate"] == 0.0


def test_q_learning_beats_random():
    tasks = TaskFactory.generate(180, seed=12)
    train, _, test = TaskFactory.split(tasks)
    q = train_q_learning(AgentEvalEnv(train, seed=3), episodes=7000, seed=4)
    qm = evaluate_policy(test, QLearningPolicy(q), seed=5)
    rm = evaluate_policy(test, RandomPolicy(seed=6), seed=6)
    assert qm["success_rate"] >= 0.85
    assert qm["success_rate"] > rm["success_rate"]
