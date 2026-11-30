FROM apache/airflow:3.3.2-python3.11

ARG AIRFLOW_VERSION=3.3.2
ARG CONSTRAINTS=https://raw.githubusercontent.com/apache/airflow/constraints-3.3.2/constraints-3.11.txt

# Runtime dependencies of paper_radar, resolved against the Airflow constraints.
# Keep this list in sync with [project.dependencies] in pyproject.toml.
RUN pip install --no-cache-dir --constraint "${CONSTRAINTS}" \
        "apache-airflow==${AIRFLOW_VERSION}" \
        "boto3" \
        "defusedxml" \
        "httpx" \
        "psycopg[binary]" \
        "pyarrow" \
        "fastembed==0.9.1" \
        "qdrant-client==1.19.0"

# BM25 files of fastembed (Qdrant/bm25) are part of the image: the task runs offline.
# qdrant-client is 1.19.0 here because the Airflow constraints pin it; the group index uses
# 1.20.0 locally, and both are within one minor version of the Qdrant 1.20 server.
ENV FASTEMBED_CACHE_PATH=/opt/airflow/fastembed_cache
RUN python -c "from fastembed.sparse.bm25 import Bm25; Bm25('Qdrant/bm25')"
ENV HF_HUB_OFFLINE=1

COPY --chown=airflow:0 pyproject.toml README.md /opt/paper-radar/
COPY --chown=airflow:0 src /opt/paper-radar/src
RUN pip install --no-cache-dir --no-deps /opt/paper-radar
