# NVDA agent + API (port 8000). Build context: repository root.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.22 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GIT_PYTHON_REFRESH=quiet
WORKDIR /app

# dependencies first (cached layer): runtime + pytest for `make test`; no DVC in the image
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --group test --no-install-project

COPY src/ src/
RUN uv sync --locked --no-dev --group test

# tests, the mock (imported by tests), scripts, and the dataset restored from the packaged DVC remote
COPY tests/ tests/
COPY mock_server/ mock_server/
COPY scripts/ scripts/
COPY dvc-storage/ dvc-storage/
COPY data/nvda.csv.dvc data/nvda.csv.dvc
RUN python scripts/restore_dataset.py data/nvda.csv.dvc dvc-storage data/nvda.csv

# non-root; the mount points exist so new named volumes inherit this ownership
RUN useradd --system --uid 10001 --home-dir /app app \
 && mkdir -p /evidence /models /data \
 && chown app:app /evidence /models
USER app

ENV DATASET_PATH=/data/nvda.csv DATASET_FALLBACK=/app/data/nvda.csv \
    EVIDENCE_PATH=/evidence MODELS_PATH=/models API_PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["python", "-m", "nvda.api"]
