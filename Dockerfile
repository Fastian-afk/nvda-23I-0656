FROM python:3.12-slim AS builder
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN python -m pip install --upgrade pip && python -m pip install --prefix=/install \
    pandas==2.2.3 numpy==2.1.3 scikit-learn==1.5.2 scipy==1.14.1 joblib==1.4.2 \
    fastapi==0.115.5 uvicorn==0.32.1 prometheus-client==0.21.0 httpx==0.27.2

FROM python:3.12-slim
WORKDIR /app
RUN groupadd --gid 10001 appgroup && useradd --uid 10001 --gid appgroup --create-home appuser
COPY --from=builder /install /usr/local
COPY --chown=appuser:appgroup data/nvda.csv ./data/nvda.csv
COPY --chown=appuser:appgroup models/model-pointer.txt ./models/model-pointer.txt
COPY --chown=appuser:appgroup models/artifacts/nvda-v1.joblib ./models/artifacts/nvda-v1.joblib
COPY --chown=appuser:appgroup models/artifacts/nvda-v1-candidate.joblib ./models/artifacts/nvda-v1-candidate.joblib
COPY --from=builder /app/src ./src
COPY --chown=appuser:appgroup evidence/ ./evidence/
RUN mkdir -p /app/data /app/models/artifacts /app/state /app/evidence && \
    chown -R appuser:appgroup /app/data /app/models /app/state /app/evidence
ENV DATA_MODE=offline
ENV DATASET_PATH=/app/data/nvda.csv
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT:-8000}/health', timeout=2)"
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
