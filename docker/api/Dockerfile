# Search API (paper_radar.api): GET /search, POST /ask and GET /health, on CPU.
FROM python:3.11.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Versions from uv.lock (project, groups api, index and rag). CI checks that this file matches
# `uv export`.
COPY docker/api/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# BM25 files of fastembed (Qdrant/bm25) are part of the image: the API runs offline.
ENV FASTEMBED_CACHE_PATH=/opt/fastembed_cache
RUN HF_HUB_DISABLE_XET=1 python -c "from fastembed.sparse.bm25 import Bm25; Bm25('Qdrant/bm25')" \
    && chmod -R a+rX /opt/fastembed_cache
ENV HF_HUB_OFFLINE=1

COPY pyproject.toml README.md /opt/paper-radar/
COPY src /opt/paper-radar/src
RUN pip install --no-cache-dir --no-deps /opt/paper-radar

RUN useradd --create-home --uid 10001 api
USER api
EXPOSE 8000
CMD ["uvicorn", "paper_radar.api:app", "--host", "0.0.0.0", "--port", "8000"]
