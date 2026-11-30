FROM python:3.11.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf

# Versions from uv.lock (groups encode and encoder), torch from the PyTorch CPU index.
# CI checks that this file matches `uv export`.
COPY docker/encoder/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Weights at the pinned revision are part of the image, so the service runs offline.
COPY src/paper_radar/embedding_model.py /tmp/embedding_model.py
RUN python -c "import runpy; from huggingface_hub import snapshot_download; \
pins = runpy.run_path('/tmp/embedding_model.py'); \
snapshot_download(pins['MODEL_ID'], revision=pins['MODEL_REVISION'], allow_patterns=[\
'config.json', 'model.safetensors', 'special_tokens_map.json', 'tokenizer.json', \
'tokenizer_config.json', 'vocab.txt'])"
ENV HF_HUB_OFFLINE=1

COPY pyproject.toml README.md /opt/paper-radar/
COPY src /opt/paper-radar/src
RUN pip install --no-cache-dir --no-deps /opt/paper-radar

RUN useradd --uid 10001 --no-create-home encoder
USER encoder
EXPOSE 8000
CMD ["uvicorn", "paper_radar.encoder_service:app", "--host", "0.0.0.0", "--port", "8000"]
