"""
Turn a repository's history into searchable chunks.

Each commit becomes:
  - one "message" chunk: subject, body and the list of files it touched
  - one "diff" chunk per file it changed: the changed lines, truncated

Every chunk repeats the commit subject, so a diff chunk still says what the change was for.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

FIELD = "\x1f"     # separates fields inside one commit header
RECORD = "\x1e"    # separates commits
MAX_DIFF_CHARS = 1500
MAX_FILES_PER_COMMIT = 20   # huge commits (vendored code, renames) would drown everything else


@dataclass
class Chunk:
    commit: str        # full hash
    short: str         # 8-char hash, used in citations
    date: str
    subject: str
    kind: str          # "message" or "diff"
    path: str          # file for diff chunks, "" for message chunks
    text: str


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def list_commits(repo: Path, limit: int) -> list[dict]:
    """Newest first, merges skipped (their changes already live in the merged commits)."""
    fmt = FIELD.join(["%H", "%h", "%cs", "%s", "%b"]) + RECORD
    output = git(repo, "log", "--no-merges", f"-n{limit}", f"--format={fmt}", "--abbrev=8")
    commits = []
    for record in output.split(RECORD):
        fields = record.strip("\n").split(FIELD)
        if len(fields) == 5:
            commits.append(dict(zip(["commit", "short", "date", "subject", "body"], fields)))
    return commits


def changed_lines(file_diff: str) -> str:
    """Keep the hunk headers and the added/removed lines; context lines add noise, not intent."""
    kept = []
    for line in file_diff.splitlines():
        is_change = line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
        if is_change or line.startswith("@@"):
            kept.append(line)
    return "\n".join(kept)[:MAX_DIFF_CHARS]


def file_diffs(repo: Path, commit: str) -> list[tuple[str, str]]:
    """(path, changed lines) for each file a commit touched."""
    patch = git(repo, "show", "--format=", "--unified=0", "--no-color", "--no-ext-diff", commit)
    diffs = []
    for section in patch.split("diff --git ")[1:]:
        header = section.split("\n", 1)[0]               # "a/path b/path"
        path = header.rsplit(" b/", 1)[-1]
        diffs.append((path, changed_lines(section)))
    return diffs[:MAX_FILES_PER_COMMIT]


def commit_chunks(repo: Path, commit: dict) -> list[Chunk]:
    diffs = file_diffs(repo, commit["commit"])
    files = ", ".join(path for path, _ in diffs)
    base = dict(commit=commit["commit"], short=commit["short"], date=commit["date"], subject=commit["subject"])

    message = f"{commit['subject']}\n{commit['body'].strip()}\nfiles: {files}"
    chunks = [Chunk(**base, kind="message", path="", text=message)]
    for path, lines in diffs:
        text = f"{commit['subject']}\nfile: {path}\n{lines}"
        chunks.append(Chunk(**base, kind="diff", path=path, text=text))
    return chunks


def read_history(repo: Path, limit: int = 2000) -> list[Chunk]:
    chunks = []
    for commit in list_commits(repo, limit):
        chunks.extend(commit_chunks(repo, commit))
    return chunks


def line_patches(repo: Path, path: str, start: int, end: int) -> dict[str, str]:
    """
    {full hash: patch} for every commit that changed lines start..end of path, newest first.
    git log -L follows the range back through history, so each patch shows only those lines.
    """
    output = git(repo, "log", "--no-merges", "--no-color", f"-L{start},{end}:{path}", f"--format={RECORD}%H")
    patches = {}
    for record in output.split(RECORD)[1:]:
        commit, _, patch = record.partition("\n")
        patches[commit.strip()] = changed_lines(patch)
    return patches
