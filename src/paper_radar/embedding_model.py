"""Embedding model references.

Two sources of the encoder:

- base: BAAI/bge-base-en-v1.5 from the Hub, pinned to a commit. The default of the encoder
  image (and of the CI), and the model of phase 4.
- finetuned: the fine-tune retained in reports/finetune.md (source 2 pilot, step 189). It is
  not published: its weights come from the output of the Kaggle kernel
  paper-radar-train-pilot-source2 and are checked by sha256, which stands for the revision.

A collection records the (model, revision) of its vectors; the encoder service reports the
pair of the model it serves, and the daily sync writes only when both match.
"""

from pathlib import Path

MODEL_ID = "BAAI/bge-base-en-v1.5"
MODEL_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
MAX_POSITIONS = 512
# From the model card, for short queries against passages. Documents get no prefix.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

INDEX_MODEL = "paper-radar-bge-base-source2-step189"
INDEX_MODEL_FILE = "model.safetensors"
INDEX_MODEL_SHA256 = "40ffd31f34e20c35ec0a98583df9bdd5b09c04859bc627759bf7327e50ae123b"
# Files needed to load it with transformers (CLS pooling and L2 norm are applied by the code).
INDEX_MODEL_FILES = ("config.json", INDEX_MODEL_FILE, "tokenizer.json", "tokenizer_config.json")
# Local copy: the best/ directory of the pilot output, downloaded from Kaggle.
INDEX_MODEL_DIR = Path("data/train_pilot_source2/train_pilot/source2/best")

SOURCES = ("base", "finetuned")


def identity(source: str) -> tuple[str, str]:
    """(model, revision) recorded for vectors of this source."""
    if source == "base":
        return MODEL_ID, MODEL_REVISION
    if source == "finetuned":
        return INDEX_MODEL, INDEX_MODEL_SHA256
    raise ValueError(f"unknown model source {source}")


def source_of(model: str | None, revision: str | None) -> str | None:
    """Source whose identity is (model, revision), None if there is none."""
    for source in SOURCES:
        if identity(source) == (model, revision):
            return source
    return None
