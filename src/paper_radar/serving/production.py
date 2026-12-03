"""Settings of production, set by the rules of reports/serving.md (phase 8).

Results on A2: no Qdrant configuration is admissible, so the vectors stay float32 with
hnsw_ef 128 (the fallback of the rule); RRF with a BM25 weight of 0.5 is the fusion with the
best nDCG@10 among those above dense only, so it is the default mode. The encoder service
stays on torch.
"""

from __future__ import annotations

from paper_radar.search import SearchSettings

# Storage of the dense vectors in the collection: float32, int8 or binary.
STORAGE = "float32"
SEARCH = SearchSettings(hnsw_ef=128, oversampling=None, dense_weight=1.0, bm25_weight=0.5)
# Default mode of /search; hybrid uses the weights of SEARCH in its RRF.
DEFAULT_MODE = "hybrid"
