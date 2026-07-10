# CPU build by default. For NVIDIA/CUDA hosts build with: docker build --build-arg EXTRAS=gpu .
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Runtime libs: libgomp1 (onnxruntime/numpy), libgl isn't needed (headless cv).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ARG EXTRAS=cpu

# Install dependencies first (better layer caching), then the project.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --extra "${EXTRAS}"

COPY src ./src
COPY README.md ./
RUN uv sync --frozen --extra "${EXTRAS}"

ENV PATH="/app/.venv/bin:${PATH}"

EXPOSE 8000
CMD ["uvicorn", "expense_ocr.app:app", "--host", "0.0.0.0", "--port", "8000"]
