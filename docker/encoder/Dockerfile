# MODEL_SOURCE picks the weights in the image: base (bge-base from the Hub at its pinned
# commit, the default and the CI) or finetuned (local weights given as the build context
# finetuned_weights, checked by sha256 here and at start-up). See paper_radar.embedding_model.
ARG MODEL_SOURCE=base

FROM python:3.11.14-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf

# Versions from uv.lock (groups encode and encoder), torch from the PyTorch CPU index.
# CI checks that this file matches `uv export`.
COPY docker/encoder/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY src/paper_radar/embedding_model.py /tmp/embedding_model.py

FROM runtime AS weights-base
# Plain HTTP download: the Xet transfer failed mid-file on this network (2026-12-02).
RUN HF_HUB_DISABLE_XET=1 python -c "import runpy; from huggingface_hub import snapshot_download; \
pins = runpy.run_path('/tmp/embedding_model.py'); \
snapshot_download(pins['MODEL_ID'], revision=pins['MODEL_REVISION'], allow_patterns=[\
'config.json', 'model.safetensors', 'special_tokens_map.json', 'tokenizer.json', \
'tokenizer_config.json', 'vocab.txt'])"
ENV ENCODER_MODEL_SOURCE=base

FROM runtime AS weights-finetuned
COPY --from=finetuned_weights config.json model.safetensors tokenizer.json tokenizer_config.json /opt/model/
RUN python -c "import hashlib, runpy; \
pins = runpy.run_path('/tmp/embedding_model.py'); \
found = hashlib.sha256(open('/opt/model/' + pins['INDEX_MODEL_FILE'], 'rb').read()).hexdigest(); \
assert found == pins['INDEX_MODEL_SHA256'], found"
ENV ENCODER_MODEL_SOURCE=finetuned \
    INDEX_MODEL_DIR=/opt/model

# Only the stage of the chosen source is built.
FROM weights-${MODEL_SOURCE}
ENV HF_HUB_OFFLINE=1

COPY pyproject.toml README.md /opt/paper-radar/
COPY src /opt/paper-radar/src
RUN pip install --no-cache-dir --no-deps /opt/paper-radar

RUN useradd --uid 10001 --no-create-home encoder
USER encoder
EXPOSE 8000
CMD ["uvicorn", "paper_radar.encoder_service:app", "--host", "0.0.0.0", "--port", "8000"]
