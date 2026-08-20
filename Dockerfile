FROM python:3.13-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./

RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY configs ./configs
COPY models ./models

RUN uv sync --frozen --no-dev


ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "fraud_detection_mlops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]