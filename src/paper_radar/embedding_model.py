"""Embedding model reference, pinned to a Hub commit."""

MODEL_ID = "BAAI/bge-base-en-v1.5"
MODEL_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
MAX_POSITIONS = 512
# From the model card, for short queries against passages. Documents get no prefix.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
