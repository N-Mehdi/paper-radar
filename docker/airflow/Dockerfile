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
        "pyarrow"

COPY --chown=airflow:0 pyproject.toml README.md /opt/paper-radar/
COPY --chown=airflow:0 src /opt/paper-radar/src
RUN pip install --no-cache-dir --no-deps /opt/paper-radar
