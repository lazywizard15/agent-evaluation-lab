FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml .
COPY agent_eval_lab ./agent_eval_lab
RUN pip install --no-cache-dir .
COPY configs ./configs
COPY scripts ./scripts
CMD ["python", "scripts/benchmark.py"]
