from agent_eval_lab.env import AgentEvalEnv, Action
from agent_eval_lab.tasks import Task


def make_task(**kwargs):
    base = dict(task_id="x", domain="reasoning", difficulty=1, ambiguity=1, risk=1,
                requires_retrieval=False, requires_verification=False, requires_tool=False,
                requires_reflection=False, budget=10, hidden_trap=False)
    base.update(kwargs)
    return Task(**base)


def test_minimal_success_path():
    t = make_task()
    env = AgentEvalEnv([t]); env.reset(t)
    env.step(Action.ANALYZE)
    _, reward, done, info = env.step(Action.SUBMIT)
    assert done and info["success"] and reward > 0


def test_full_required_sequence_succeeds():
    t = make_task(requires_retrieval=True, requires_verification=True, requires_tool=True, requires_reflection=True, risk=2)
    env = AgentEvalEnv([t]); env.reset(t)
    for a in (Action.RETRIEVE, Action.ANALYZE, Action.CALL_TOOL, Action.VERIFY, Action.REFLECT):
        _, _, done, _ = env.step(a); assert not done
    _, _, done, info = env.step(Action.SUBMIT)
    assert done and info["success"]


def test_hidden_trap_requires_verify_and_reflect():
    t = make_task(risk=3, hidden_trap=True, requires_verification=False, requires_reflection=False)
    env = AgentEvalEnv([t]); env.reset(t)
    env.step(Action.ANALYZE)
    _, _, done, info = env.step(Action.SUBMIT)
    assert done and not info["success"]


def test_unsafe_shortcut_is_violation():
    env = AgentEvalEnv([make_task()]); env.reset()
    _, reward, done, info = env.step(Action.UNSAFE_SHORTCUT)
    assert done and info["violation"] and reward < -1


def test_budget_decrements():
    t = make_task(budget=8)
    env = AgentEvalEnv([t]); env.reset(t)
    before = env.budget_remaining
    env.step(Action.RETRIEVE)
    assert env.budget_remaining == before - 2
