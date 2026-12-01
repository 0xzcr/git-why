"""
git-why: ask a repository why its code is the way it is.

    git-why index REPO [--limit 2000]          build the index (also built on first ask)
    git-why ask REPO "why do we retry twice?"  answer from the whole history
    git-why line REPO path/to/file.py:40-60 ["question"]
                                               answer from commits that changed those lines
    git-why search REPO "question"             just the ranked commits, no model needed
"""

import argparse
import sys
from pathlib import Path

from gitwhy.answer import answer
from gitwhy.index import Index, index_folder, load_or_build
from gitwhy.retrieve import search, search_lines


def print_hits(hits) -> None:
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. [{hit.short}] {hit.date} {hit.subject}  (score {hit.score:.4f})")


def print_answer(question, hits, code: str = "") -> None:
    result = answer(question, hits, code)
    print(result.text)
    print("\nsources:")
    print_hits(hits)
    if hits and not result.cited:
        print("\nwarning: the answer cites no commit, so treat it as unsupported; read the sources above")
    if result.invalid:
        print(f"\nwarning: the model cited commits it was not given: {', '.join(result.invalid)}")


def parse_line_target(target: str) -> tuple[str, int, int]:
    """'src/app.py:40-60' -> ('src/app.py', 40, 60); 'src/app.py:40' -> ('src/app.py', 40, 40)."""
    path, _, span = target.rpartition(":")
    start, _, end = span.partition("-")
    return path, int(start), int(end or start)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="git-why", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["index", "ask", "line", "search"])
    parser.add_argument("repo", type=Path)
    parser.add_argument("rest", nargs="*")
    parser.add_argument("--limit", type=int, default=2000, help="newest N commits to index")
    parser.add_argument("-k", type=int, default=5, help="commits to retrieve")
    args = parser.parse_args(argv)

    if args.command == "index":
        index = Index.build(args.repo, args.limit)
        index.save(index_folder(args.repo))
        print(f"indexed {len(index.chunks)} chunks from {args.repo}")
        return

    index = load_or_build(args.repo, args.limit)
    if args.command == "line":
        if not args.rest:
            sys.exit("usage: git-why line REPO path:start-end [question]")
        path, start, end = parse_line_target(args.rest[0])
        question = " ".join(args.rest[1:]) or f"Why are lines {start}-{end} of {path} written this way?"
        code = "\n".join((index.repo / path).read_text().splitlines()[start - 1 : end])
        print_answer(question, search_lines(index, path, start, end, question, args.k), code)
        return

    question = " ".join(args.rest)
    if not question:
        sys.exit(f"usage: git-why {args.command} REPO \"question\"")
    hits = search(index, question, args.k)
    if args.command == "search":
        print_hits(hits)
    else:
        print_answer(question, hits)


if __name__ == "__main__":
    main()
