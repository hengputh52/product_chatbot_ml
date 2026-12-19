FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ONNX_THREADS=1 \
    IR_DENSE=0 \
    IR_RERANK=0 \
    API_HOST=0.0.0.0 \
    PORT=8000

# Install third-party production dependencies in a cached layer before copying src/
COPY requirements.prod.txt pyproject.toml ./
RUN grep -vE '^\s*(-e\s|\#|$)' requirements.prod.txt > /tmp/reqs-third-party.txt && \
    pip install --no-cache-dir -r /tmp/reqs-third-party.txt && \
    rm -f /tmp/reqs-third-party.txt

COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

# Optional: pass --build-arg PRELOAD_ONNX=1 when deploying on >=1GB RAM with IR_DENSE=1 / IR_RERANK=1.
ARG PRELOAD_ONNX=0
ENV FASTEMBED_CACHE_PATH=/opt/fastembed
RUN if [ "$PRELOAD_ONNX" = "1" ]; then \
      python -c "from catalogsearch.training.build_indices import ONNX_MODEL, embedding_model; from catalogsearch.deployment.retrieval import cross_encoder; embedding_model(ONNX_MODEL); cross_encoder()"; \
    fi
ENV HF_HUB_OFFLINE=1

COPY data/labeled ./data/labeled
COPY data/processed/indices ./data/processed/indices
COPY db ./db
COPY models ./models

# Allow non-root container users (e.g., Hugging Face Spaces UID 1000) to write local fallback logs & feedback
RUN mkdir -p /app/logs && chmod -R 777 /app/logs /app/data/labeled

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/api/v1/health')" || exit 1

CMD ["sh", "-c", "uvicorn catalogsearch.deployment.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 32 --proxy-headers"]
