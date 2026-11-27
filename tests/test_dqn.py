from agent_eval_lab.tasks import TaskFactory
from agent_eval_lab.env import AgentEvalEnv
from agent_eval_lab.policies.dqn import train_dqn, DQNPolicy
from agent_eval_lab.evaluation import evaluate_policy


def test_dqn_smoke_training():
    tasks = TaskFactory.generate(60, seed=8)
    train, _, test = TaskFactory.split(tasks)
    net = train_dqn(AgentEvalEnv(train, seed=9), episodes=80, seed=10, batch_size=16)
    m = evaluate_policy(test, DQNPolicy(net), seed=11)
    assert 0.0 <= m["success_rate"] <= 1.0
