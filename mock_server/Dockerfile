# Local mock of the central market API (development only). Build context: repository root.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.22 /uv /usr/local/bin/uv
WORKDIR /app
COPY mock_server/requirements.txt mock_server/requirements.txt
RUN uv pip install --system --no-cache -r mock_server/requirements.txt
COPY mock_server/ mock_server/
# warm-up history = the DVC-versioned development CSV, restored from the packaged remote
COPY scripts/restore_dataset.py scripts/restore_dataset.py
COPY dvc-storage/ dvc-storage/
COPY data/nvda.csv.dvc data/nvda.csv.dvc
RUN python scripts/restore_dataset.py data/nvda.csv.dvc dvc-storage data/nvda.csv && rm -rf dvc-storage
RUN useradd --system --uid 10001 mock
USER mock
ENV MOCK_DATASET=/app/data/nvda.csv
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"
CMD ["uvicorn", "mock_server.app:app", "--host", "0.0.0.0", "--port", "8080"]
