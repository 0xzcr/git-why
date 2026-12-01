"""
Retrieval quality on question sets whose answer is a known commit.

    python -m eval.run_eval eval/dev_vaelos.json eval/heldout_crewai.json

For each mode (bm25, dense, hybrid) it reports recall@1, recall@5 and MRR: how often the
commit that holds the answer is ranked first, is in the top five, and the mean of 1/rank.
Design choices were made on the dev set only; the held-out set (another project's history,
questions written without looking at results) is the number to trust.
"""

import json
import sys
from pathlib import Path

from gitwhy.index import load_or_build
from gitwhy.retrieve import search

MODES = ["bm25", "dense", "hybrid"]


def rank_of(index, question: str, commit: str, mode: str) -> int | None:
    hits = search(index, question, k=20, mode=mode)
    for rank, hit in enumerate(hits, start=1):
        if hit.commit == commit:
            return rank
    return None


def summarize(ranks: list) -> dict:
    total = len(ranks)
    return {
        "recall@1": sum(rank == 1 for rank in ranks) / total,
        "recall@5": sum(rank is not None and rank <= 5 for rank in ranks) / total,
        "mrr": sum(1 / rank for rank in ranks if rank) / total,
    }


def evaluate(path: Path) -> None:
    spec = json.loads(path.read_text())
    repo = Path(spec["repo"]).resolve()   # relative paths are relative to where you run the eval
    index = load_or_build(repo, spec["limit"])
    print(f"\n{path.name}: {len(spec['questions'])} questions over {spec['limit']} commits of {repo.name} ({len(index.chunks)} chunks)")
    print(f"{'mode':<8}{'recall@1':>10}{'recall@5':>10}{'MRR':>8}")
    for mode in MODES:
        ranks = [rank_of(index, row["question"], row["commit"], mode) for row in spec["questions"]]
        scores = summarize(ranks)
        print(f"{mode:<8}{scores['recall@1']:>10.0%}{scores['recall@5']:>10.0%}{scores['mrr']:>8.2f}")


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        evaluate(Path(argument))
