"""Tests that need no model: history parsing, BM25, ranking, citations, CLI parsing."""

import subprocess

import numpy as np
import pytest

from gitwhy.answer import check_citations
from gitwhy.bm25 import BM25, tokenize
from gitwhy.cli import parse_line_target
from gitwhy.history import line_patches, read_history
from gitwhy.index import Index
from gitwhy.retrieve import Hit, ranks_from_scores, search


def commit(repo, path, content, message):
    (repo / path).write_text(content)
    subprocess.run(["git", "-C", str(repo), "add", path], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", message], check=True)


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "test"], check=True)
    commit(tmp_path, "pay.py", "def charge():\n    send()\n", "Add charge")
    commit(tmp_path, "pay.py", "def charge():\n    send(retries=2)\n", "Cap retries at two\n\nA third retry double-charged cards.")
    commit(tmp_path, "readme.md", "# shop\n", "Add readme")
    return tmp_path


def test_history_has_a_message_and_a_diff_chunk_per_file(repo):
    chunks = read_history(repo)
    subjects = {chunk.subject for chunk in chunks}
    assert subjects == {"Add charge", "Cap retries at two", "Add readme"}
    retry = [chunk for chunk in chunks if chunk.subject == "Cap retries at two"]
    assert {chunk.kind for chunk in retry} == {"message", "diff"}
    assert "double-charged" in retry[0].text           # the body is kept: it holds the why
    assert "+    send(retries=2)" in retry[1].text       # the diff keeps changed lines


def test_line_patches_only_lists_commits_that_touched_the_range(repo):
    patches = line_patches(repo, "pay.py", 2, 2)
    subjects = [subprocess.run(["git", "-C", str(repo), "show", "-s", "--format=%s", commit], capture_output=True, text=True).stdout.strip() for commit in patches]
    assert subjects == ["Cap retries at two", "Add charge"]   # newest first; the readme commit is excluded


def test_bm25_search_ranks_the_commit_that_explains_the_change(repo):
    chunks = read_history(repo)
    index = Index(repo, chunks, np.zeros((len(chunks), 4)))   # bm25 mode never reads the vectors
    hits = search(index, "why are retries capped?", k=3, mode="bm25")
    assert hits[0].subject == "Cap retries at two"


def test_tokenize_drops_question_words_splits_identifiers_and_stems():
    assert tokenize("How does parseConfig handle max_retries?") == ["parse", "config", "handle", "max", "retry"]
    assert tokenize("phones") == tokenize("phone")
    assert tokenize("fixes detected") == tokenize("fix detect")


def test_bm25_prefers_documents_with_rare_matching_terms():
    scores = BM25(["retry the charge", "the the the", "charge card retry retry"]).scores("retry")
    assert scores[1] == 0
    assert scores[2] > scores[0]


def test_ranks_from_scores():
    assert ranks_from_scores([0.1, 0.9, 0.5]).tolist() == [2, 0, 1]


def test_citations_outside_the_evidence_are_flagged():
    hits = [Hit("a" * 40, "aaaaaaaa", "2026-01-01", "s", 1.0, [])]
    cited, invalid = check_citations("Capped [aaaaaaaa]. Also [bbbbbbbb] and [aaaaaaaa] again.", hits)
    assert cited == ["aaaaaaaa"]
    assert invalid == ["bbbbbbbb"]


def test_parse_line_target():
    assert parse_line_target("src/app.py:40-60") == ("src/app.py", 40, 60)
    assert parse_line_target("src/app.py:7") == ("src/app.py", 7, 7)
