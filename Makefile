install:
	python -m pip install -e '.[dev]'

test:
	pytest -q

benchmark:
	python scripts/benchmark.py

clean:
	rm -rf .pytest_cache __pycache__ agent_eval_lab.egg-info artifacts/*.json artifacts/*.jsonl

llm-eval:
	python scripts/evaluate_llm.py
