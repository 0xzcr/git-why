"""
Build, save and load a repository's index: its chunks plus one embedding per chunk.

Stored under .git-why/<repo name>/ next to where you run git-why, so the
repository itself is never written to.
"""

import json
from dataclasses import asdict
from functools import cache
from pathlib import Path

import numpy as np

from gitwhy.bm25 import BM25
from gitwhy.history import Chunk, read_history

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# bge models are trained to embed queries with this instruction prefix and documents without it
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
INDEX_ROOT = Path(".git-why")


@cache
def embedder():
    from sentence_transformers import SentenceTransformer  # imported late: it pulls in torch

    return SentenceTransformer(EMBEDDING_MODEL)


def embed_documents(texts: list[str]) -> np.ndarray:
    return embedder().encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=len(texts) > 500)


def embed_query(text: str) -> np.ndarray:
    return embedder().encode([QUERY_PREFIX + text], normalize_embeddings=True)[0]


class Index:
    def __init__(self, repo: Path, chunks: list[Chunk], vectors: np.ndarray):
        self.repo = repo
        self.chunks = chunks
        self.vectors = vectors
        self.bm25 = BM25([chunk.text for chunk in chunks])

    @classmethod
    def build(cls, repo: Path, limit: int = 2000) -> "Index":
        chunks = read_history(repo, limit)
        return cls(repo, chunks, embed_documents([chunk.text for chunk in chunks]))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"repo": str(self.repo), "chunks": [asdict(chunk) for chunk in self.chunks]}
        (folder / "chunks.json").write_text(json.dumps(meta))
        np.save(folder / "vectors.npy", self.vectors)

    @classmethod
    def load(cls, folder: Path) -> "Index":
        meta = json.loads((folder / "chunks.json").read_text())
        chunks = [Chunk(**chunk) for chunk in meta["chunks"]]
        return cls(Path(meta["repo"]), chunks, np.load(folder / "vectors.npy"))


def index_folder(repo: Path) -> Path:
    return INDEX_ROOT / repo.resolve().name


def load_or_build(repo: Path, limit: int = 2000) -> Index:
    folder = index_folder(repo)
    if (folder / "chunks.json").exists():
        return Index.load(folder)
    index = Index.build(repo, limit)
    index.save(folder)
    return index
