"""Settings of production, set by the rules of reports/serving.md (phase 8).

Results on A2: no Qdrant configuration is admissible under the rule, whose fallback (float32,
hnsw_ef 128) is dominated by int8 with hnsw_ef 128 in quality and latency; int8 was chosen
over the fallback (decision recorded in reports/serving.md) and applied in place to the
production collection (paper_radar.serving.apply_storage). RRF with a BM25 weight of 0.5 is
the fusion with the best nDCG@10 among those above dense only, so it is the default mode.
The encoder service stays on torch.
"""

from __future__ import annotations

from paper_radar.search import SearchSettings

# Storage of the dense vectors in the collection: float32, int8 or binary.
STORAGE = "int8"
# Oversampling of the grid for int8: 200 candidates rescored for the top 100.
SEARCH = SearchSettings(hnsw_ef=128, oversampling=2.0, dense_weight=1.0, bm25_weight=0.5)
# Default mode of /search; hybrid uses the weights of SEARCH in its RRF.
DEFAULT_MODE = "hybrid"
