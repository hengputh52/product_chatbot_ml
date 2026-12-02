FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_HOST=0.0.0.0 \
    PORT=8000

COPY requirements.prod.txt pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.prod.txt

COPY data/labeled ./data/labeled
COPY data/processed/indices ./data/processed/indices
COPY db ./db
COPY models ./models

# Allow non-root container users (e.g., Hugging Face Spaces UID 1000) to write logs & feedback
RUN mkdir -p /app/logs && chmod -R 777 /app/logs /app/data/labeled

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health')" || exit 1

CMD ["sh", "-c", "uvicorn catalogsearch.deployment.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
