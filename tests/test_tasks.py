from agent_eval_lab.tasks import TaskFactory


def test_task_generation_is_deterministic():
    assert TaskFactory.generate(10, seed=4) == TaskFactory.generate(10, seed=4)


def test_distribution_shift_is_harder():
    iid = TaskFactory.generate(300, seed=1)
    hard = TaskFactory.generate(300, seed=1, shift="hard")
    assert sum(t.difficulty for t in hard)/len(hard) > sum(t.difficulty for t in iid)/len(iid)


def test_split_conserves_tasks():
    tasks = TaskFactory.generate(101, seed=2)
    a,b,c = TaskFactory.split(tasks)
    assert len(a)+len(b)+len(c) == len(tasks)
