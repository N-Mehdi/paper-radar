"""bge encoder on any device: CLS pooling, L2 normalization, float16 weights on CUDA.

Same steps as kaggle/encode_corpus, shared by the later Kaggle scripts. torch and
transformers are imported on call, so the module loads without the encode group.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from paper_radar.embed.shards import batches_by_tokens, file_sha256
from paper_radar.embedding_model import (
    INDEX_MODEL_DIR,
    INDEX_MODEL_FILE,
    INDEX_MODEL_SHA256,
    MODEL_ID,
    MODEL_REVISION,
)

TOKEN_BUDGET = 65536
MAX_BATCH = 512


def load_model(model_name: str, revision: str | None, device: str) -> tuple[Any, Any]:
    """(tokenizer, model). model_name is a Hub id or a local directory (revision None)."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModel.from_pretrained(model_name, revision=revision)
    if device.startswith("cuda"):
        model = model.half()
    return tokenizer, model.to(device).eval()


def check_index_model(directory: Path) -> None:
    """Raise unless directory holds the pinned weights of the fine-tuned model."""
    found = file_sha256(Path(directory) / INDEX_MODEL_FILE)
    if found != INDEX_MODEL_SHA256:
        raise RuntimeError(f"index model sha256 {found}, expected {INDEX_MODEL_SHA256}")


def load_index_model(device: str, directory: Path = INDEX_MODEL_DIR) -> tuple[Any, Any]:
    """(tokenizer, model) of the fine-tuned model from a local directory, after the sha256
    check."""
    check_index_model(directory)
    return load_model(str(directory), None, device)


def load_source(source: str, device: str, directory: Path = INDEX_MODEL_DIR) -> tuple[Any, Any]:
    """(tokenizer, model) of a source of paper_radar.embedding_model: base from the Hub at
    its pinned commit, finetuned from directory."""
    if source == "base":
        return load_model(MODEL_ID, MODEL_REVISION, device)
    if source == "finetuned":
        return load_index_model(device, directory)
    raise ValueError(f"unknown model source {source}")


def compute_dtype(device: str) -> str:
    return "float16" if device.startswith("cuda") else "float32"


def encode(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    max_length: int,
    device: str,
    token_budget: int = TOKEN_BUDGET,
    max_batch: int = MAX_BATCH,
) -> np.ndarray:
    """float32 unit vectors, one row per text in input order. Batches group similar lengths."""
    import torch
    import torch.nn.functional as F

    lengths = []
    for ids in tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]:
        lengths.append(len(ids))
    order = sorted(range(len(texts)), key=lambda position: lengths[position])
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    for positions in batches_by_tokens(lengths, order, token_budget, max_batch):
        batch_texts = []
        for position in positions:
            batch_texts.append(texts[position])
        batch = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state[:, 0]
        vectors[positions] = F.normalize(hidden.float(), dim=-1).cpu().numpy()
    return vectors
