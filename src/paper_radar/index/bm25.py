"""BM25 in Qdrant, two options over the same normalized text.

sparse: term weights computed client-side by fastembed (Qdrant/bm25), the IDF part applied by
Qdrant with the idf modifier of the sparse vector. avg_len must be measured on the corpus.
fulltext: BM25 scoring of a full-text payload index (Qdrant 1.20+). The index keeps document
lengths and term statistics itself, k and b are given with each query.

Both use k=1.2, b=0.75, English stopwords and the English Snowball stemmer.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

K = 1.2
B = 0.75
LANGUAGE = "english"
FASTEMBED_MODEL = "Qdrant/bm25"
# fastembed drops tokens longer than this; the full-text index gets the same limit.
MAX_TOKEN_LEN = 40
OPTIONS = ("sparse", "fulltext")


def load_sparse_model(avg_len: float = 256.0) -> Any:
    from fastembed.sparse.bm25 import Bm25

    return Bm25(FASTEMBED_MODEL, k=K, b=B, avg_len=avg_len, language=LANGUAGE)


def document_length(model: Any, text: str) -> int:
    """Length used by fastembed 0.9.1 in its BM25 formula: tokens left after removing
    punctuation, stopwords and long tokens, as in Bm25.raw_embed."""
    from fastembed.common.utils import remove_non_alphanumeric

    tokens = model.tokenizer.tokenize(remove_non_alphanumeric(text))
    return len(model._stem(tokens))


def length_sum(texts: Iterable[str]) -> tuple[int, int]:
    """(sum of document lengths, document count), for one worker."""
    model = load_sparse_model()
    total = 0
    count = 0
    for text in texts:
        total += document_length(model, text)
        count += 1
    return total, count


def sparse_vector(embedding: Any) -> Any:
    from qdrant_client import models

    return models.SparseVector(
        indices=embedding.indices.tolist(), values=embedding.values.astype(float).tolist()
    )


def sparse_documents(model: Any, texts: list[str], parallel: int | None = None) -> list[Any]:
    vectors = []
    for embedding in model.embed(texts, batch_size=256, parallel=parallel):
        vectors.append(sparse_vector(embedding))
    return vectors


def sparse_query(model: Any, text: str) -> Any:
    for embedding in model.query_embed(text):
        return sparse_vector(embedding)
    raise ValueError("no query embedding")


def text_index_params() -> Any:
    from qdrant_client import models

    return models.TextIndexParams(
        type=models.TextIndexType.TEXT,
        tokenizer=models.TokenizerType.WORD,
        lowercase=True,
        max_token_len=MAX_TOKEN_LEN,
        stopwords=models.Language.ENGLISH,
        stemmer=models.SnowballParams(
            type=models.Snowball.SNOWBALL, language=models.SnowballLanguage.ENGLISH
        ),
        scoring=models.TextScoringParams(type=models.TextScoringType.BM25),
    )


def text_query(text: str) -> Any:
    from qdrant_client import models

    return models.TextQuery(
        text=models.TextQueryInput(
            query=text, scoring=models.Bm25Scoring(bm25=models.Bm25Params(k=K, b=B))
        )
    )
