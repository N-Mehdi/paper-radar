"""bge encoder on any device: CLS pooling, L2 normalization, float16 weights on CUDA.

Same steps as kaggle/encode_corpus, shared by the later Kaggle scripts. torch and
transformers are imported on call, so the module loads without the encode group.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from paper_radar.embed.shards import batches_by_tokens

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
