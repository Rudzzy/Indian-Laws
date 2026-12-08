FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
COPY lexrag ./lexrag
RUN pip install --no-cache-dir uv && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && uv pip install --system --no-cache .

COPY eval ./eval
COPY configs ./configs
COPY data/manifest.csv ./data/manifest.csv
COPY data/processed ./data/processed
COPY results ./results

EXPOSE 8000

CMD ["uvicorn", "lexrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
