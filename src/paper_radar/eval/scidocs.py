"""SCIDOCS from BEIR, pinned to Hub commits and checked by sha256.

The data is CC BY-SA 4.0 and is never copied into the repository: it is downloaded to
data/scidocs (ignored by git) or to a temporary directory on Kaggle. Queries are paper titles,
stored in the `text` field with an empty `title`. Documents are title and abstract. A qrels
score of 1 marks a relevant document, 0 a judged non-relevant one.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from paper_radar.embed.shards import file_sha256
from paper_radar.embedding_model import QUERY_INSTRUCTION
from paper_radar.text.normalize import document_text, normalize_text

DEFAULT_DIR = Path("data/scidocs")
QUERY_MAX_TOKENS = 64
DOCUMENT_MAX_TOKENS = 512


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    filename: str
    sha256: str


CORPUS = Source(
    "BeIR/scidocs",
    "acebceec772628c6679d76d6cff30ad517d17f4e",
    "corpus/corpus-00000-of-00001.parquet",
    "e1855cbf47a19e4ff1fc870674c3c441bc5a32a76ecc151851d4452a9aa43a28",
)
QUERIES = Source(
    "BeIR/scidocs",
    "acebceec772628c6679d76d6cff30ad517d17f4e",
    "queries/queries-00000-of-00001.parquet",
    "f9ad7adff7d396e652789de371f69b5a3adfa8f39e1f37fff728c231e7db3202",
)
QRELS = Source(
    "BeIR/scidocs-qrels",
    "735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc",
    "test.tsv",
    "dcd3d7f77417294bb6f338537f3c28d8a5ea72b30fe6633f407fa85528767e35",
)
SOURCES = {"corpus": CORPUS, "queries": QUERIES, "qrels": QRELS}


def repo_dir(directory: Path, source: Source) -> Path:
    return directory / source.repo.replace("/", "__")


def local_path(directory: Path, source: Source) -> Path:
    return repo_dir(directory, source) / source.filename


def download(directory: Path = DEFAULT_DIR) -> dict[str, Path]:
    """Fetch the three files if needed and check their sha256. Returns name -> path."""
    return download_sources(directory, SOURCES)


def download_sources(directory: Path, sources: dict[str, Source]) -> dict[str, Path]:
    """Fetch pinned Hub files if needed and check their sha256. Returns name -> path."""
    from huggingface_hub import hf_hub_download

    paths = {}
    for name, source in sources.items():
        target = local_path(directory, source)
        if not target.exists() or file_sha256(target) != source.sha256:
            hf_hub_download(
                source.repo,
                source.filename,
                repo_type="dataset",
                revision=source.revision,
                local_dir=repo_dir(directory, source),
            )
        if file_sha256(target) != source.sha256:
            raise RuntimeError(f"{source.repo}/{source.filename}: sha256 differs from the pin")
        paths[name] = target
    return paths


def source_record(sources: dict[str, Source] | None = None) -> dict[str, dict[str, str]]:
    """Repos, revisions, files and sha256 for manifests and reports."""
    record = {}
    for name, source in (SOURCES if sources is None else sources).items():
        record[name] = {
            "repo": source.repo,
            "revision": source.revision,
            "file": source.filename,
            "sha256": source.sha256,
        }
    return record


def read_corpus(path: Path) -> list[tuple[str, str, str]]:
    """(id, title, text) in file order."""
    table = pq.read_table(path, columns=["_id", "title", "text"])
    rows = []
    for doc_id, title, text in zip(
        table.column("_id").to_pylist(),
        table.column("title").to_pylist(),
        table.column("text").to_pylist(),
        strict=True,
    ):
        rows.append((doc_id, title or "", text or ""))
    return rows


def read_queries(path: Path) -> list[tuple[str, str]]:
    """(id, title of the query paper) in file order. The title is in the text field."""
    table = pq.read_table(path, columns=["_id", "title", "text"])
    rows = []
    for query_id, title, text in zip(
        table.column("_id").to_pylist(),
        table.column("title").to_pylist(),
        table.column("text").to_pylist(),
        strict=True,
    ):
        if title:
            raise ValueError(f"query {query_id} has a title field; expected text only")
        rows.append((query_id, text or ""))
    return rows


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    """query id -> {document id: score}, scores 0 included."""
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        if header != ["query-id", "corpus-id", "score"]:
            raise ValueError(f"unexpected qrels header {header}")
        for query_id, doc_id, score in reader:
            qrels.setdefault(query_id, {})[doc_id] = int(score)
    return qrels


def relevant(qrels: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    """Only the pairs with a positive score."""
    kept: dict[str, dict[str, int]] = {}
    for query_id, judged in qrels.items():
        for doc_id, score in judged.items():
            if score > 0:
                kept.setdefault(query_id, {})[doc_id] = score
    return kept


def scidocs_document_text(title: str, text: str) -> str:
    """Same text as the arXiv corpus: normalized title, a space, normalized abstract."""
    return document_text(title, text)


def scidocs_query_text(text: str, instruction: bool = True) -> str:
    """Normalized title, with the bge instruction for dense and without it for BM25."""
    normalized = normalize_text(text)
    return QUERY_INSTRUCTION + normalized if instruction else normalized
