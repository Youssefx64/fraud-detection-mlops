# Use a compact, supported Python runtime for the API container.
FROM python:3.13-slim

# Keep application files and the virtual environment isolated under /app.
WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv

# Copy dependency and package metadata
COPY pyproject.toml uv.lock README.md ./

# Install dependencies without installing the project
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source
COPY src ./src
COPY configs ./configs
COPY models ./models

# Install the project
RUN uv sync --frozen --no-dev

# Prefer the project virtual environment and flush logs immediately in containers.
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# Document the HTTP port served by Uvicorn.
EXPOSE 8000

# Start the FastAPI application for containerized inference.
CMD ["uvicorn", "fraud_detection_mlops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
