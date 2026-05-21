# syntax=docker/dockerfile:1.6
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf-cache \
    SENTENCE_TRANSFORMERS_HOME=/app/.hf-cache \
    AGENTIC_RAG_INDEX=/data/index

WORKDIR /app

# System deps kept minimal — pypdf is pure-Python, sentence-transformers
# downloads a torch wheel from PyPI.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Pre-download the embedding model into the image so cold starts don't
# stall on a ~90MB HF download.
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY agent ./agent
COPY rag   ./rag
COPY tools ./tools
COPY api   ./api
COPY cli.py ./cli.py

# Persist the vector index outside the image layer.
RUN mkdir -p /data/index
VOLUME ["/data"]

EXPOSE 7860
CMD ["sh", "-c", "uvicorn api.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
