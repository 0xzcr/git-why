"""
Rank commits for a question.

Keyword (BM25) and semantic (embedding) rankings over chunks are fused with reciprocal rank
fusion, then chunks are grouped by commit: a commit scores as well as its best chunk.
"""

from dataclasses import dataclass

import numpy as np

from gitwhy.history import Chunk, line_patches
from gitwhy.index import Index, embed_query

RRF_K = 60   # the constant from Cormack et al. (2009); dampens the weight of top ranks


@dataclass
class Hit:
    commit: str
    short: str
    date: str
    subject: str
    score: float
    evidence: list[Chunk]   # this commit's best-matching chunks, best first


def ranks_from_scores(scores) -> np.ndarray:
    """Rank of every item (0 = best) from its score."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(len(order))
    return ranks


def chunk_scores(index: Index, question: str, mode: str) -> np.ndarray:
    """One score per chunk; higher is better. mode: "bm25", "dense" or "hybrid"."""
    keyword = index.bm25.scores(question)
    if mode == "bm25":
        return np.asarray(keyword)
    semantic = index.vectors @ embed_query(question)
    if mode == "dense":
        return semantic
    # reciprocal rank fusion: robust to the two scores living on unrelated scales
    return 1 / (RRF_K + ranks_from_scores(keyword)) + 1 / (RRF_K + ranks_from_scores(semantic))


def group_by_commit(chunks: list[Chunk], scores: np.ndarray, allowed: set[str] | None) -> dict[str, Hit]:
    hits: dict[str, Hit] = {}
    for position in np.argsort(-scores, kind="stable"):
        chunk = chunks[position]
        if allowed is not None and chunk.commit not in allowed:
            continue
        hit = hits.get(chunk.commit)
        if hit is None:
            hit = Hit(chunk.commit, chunk.short, chunk.date, chunk.subject, float(scores[position]), [])
            hits[chunk.commit] = hit
        if len(hit.evidence) < 3:
            hit.evidence.append(chunk)
    return hits


def search(index: Index, question: str, k: int = 5, mode: str = "hybrid", allowed: set[str] | None = None) -> list[Hit]:
    """Top-k commits for the question, optionally restricted to a set of commit hashes."""
    scores = chunk_scores(index, question, mode)
    hits = group_by_commit(index.chunks, scores, allowed)
    return sorted(hits.values(), key=lambda hit: hit.score, reverse=True)[:k]


def search_lines(index: Index, path: str, start: int, end: int, question: str, k: int = 5) -> list[Hit]:
    """
    "Why are these lines like this?": only commits that actually changed the lines are
    candidates (git log -L), ranked by how well they match the question.
    """
    patches = line_patches(index.repo, path, start, end)
    hits = search(index, question, k=k, allowed=set(patches))
    for hit in hits:
        # the whole-file diff can be about other lines; evidence is this range's patch plus the message
        text = f"{hit.subject}\nchanges to {path} lines {start}-{end}:\n{patches[hit.commit]}"
        lines = Chunk(hit.commit, hit.short, hit.date, hit.subject, "lines", path, text)
        hit.evidence = [lines, *message_chunks(hit)]
    return hits


def message_chunks(hit: Hit) -> list[Chunk]:
    return [chunk for chunk in hit.evidence if chunk.kind == "message"]
