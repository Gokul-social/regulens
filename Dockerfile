# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# This service only ever does CPU inference (no GPU on Cloud Run), but
# sentence-transformers pulls in torch's default (CUDA-enabled) wheel,
# which alone is several GB. Install the CPU-only wheel first so pip's
# resolver is satisfied before requirements.txt asks for torch transitively.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the cross-encoder so it's baked into the image layer instead
# of downloaded on the first request (see scripts/warm_reranker_cache.py).
COPY scripts/warm_reranker_cache.py scripts/warm_reranker_cache.py
RUN python scripts/warm_reranker_cache.py

COPY src/ src/
COPY entrypoint.sh entrypoint.sh
RUN chmod +x entrypoint.sh

EXPOSE 8080

ENTRYPOINT ["./entrypoint.sh"]
