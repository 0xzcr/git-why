# git-why

Ask a repository **why** its code is the way it is.

Code shows *what* a program does. The reasons usually live in commit messages and diffs: a retry capped at two because a third double-charged cards, a flag removed because it hung one provider's API. `git blame` points at one commit for one line. git-why searches the whole history for the commits that explain a question, then has a local model answer from those commits only, citing each one.

```console
$ git-why ask ../crewAI "Why is strict mode no longer passed to Bedrock's Converse API?"
Strict mode was no longer passed to Bedrock's Converse API because it caused the API
requests to hang until a timeout. To resolve this issue, strict forwarding and schema
sanitization were dropped from the Bedrock provider.

sources:
1. [94e7d86d] 2026-04-15 fix: stop forwarding strict mode to Bedrock Converse API
2. [6efa142e] 2026-04-10 fix: forward strict mode to Anthropic and Bedrock providers
...
```

```console
$ git-why line ../vaelos-silicon scripts/common.sh:44-50
```

Line mode answers for a range of lines. The only candidate commits are the ones that actually changed those lines (`git log -L` follows the range back through renames and moves). The model sees the lines as they are now, plus each commit's patch for that range, not the whole-file diff.

## How it works

1. **Chunking.** Every commit becomes one *message* chunk (subject, body, files touched), plus one *diff* chunk per file that keeps only the changed lines. Each chunk repeats the subject, so a diff still says what it was for.
2. **Retrieval.** Two rankings are combined with [reciprocal rank fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf):
   - BM25 handles exact identifiers, flags and error strings. It splits camelCase and snake_case, drops question words, and applies light stemming.
   - `bge-small-en-v1.5` embeddings handle paraphrase.
   
   Chunks are then grouped by commit, and a commit scores as well as its best chunk.
3. **Answering.** Any OpenAI-compatible endpoint works; the default is Ollama on localhost, so no key is needed. The prompt allows only the given commits and asks the model to say so when the history shows *what* changed but not *why*.
4. **Citation check.**
   - Hashes the model cites but was never shown are flagged as invented.
   - An answer that cites nothing gets a warning instead of passing as grounded.

## Does retrieval find the right commit?

`eval/` holds questions whose answer is one known commit. Each question is paraphrased so it shares few words with the commit subject. Design choices (hybrid fusion, stopwords, stemming) were made on the **dev** set only. The **held-out** set comes from another project's history, and its questions were written before any results were seen.

| | dev: vaelos-silicon, 10 q | | | held-out: crewAI, 20 q, 800 commits | | |
|---|---|---|---|---|---|---|
| mode | recall@1 | recall@5 | MRR | recall@1 | recall@5 | MRR |
| BM25 | 70% | 70% | 0.74 | 60% | 90% | 0.71 |
| dense | 80% | 90% | 0.84 | 65% | 100% | 0.81 |
| **hybrid** (default) | 70% | **100%** | 0.78 | **75%** | 95% | **0.85** |

On held-out data, hybrid ranks the right commit first 75% of the time, against 60–65% for either retriever alone. Dense retrieval alone has the best recall@5. Thirty questions is a small sample: treat differences of one or two questions as noise.

The answer model matters more than retrieval:
- `qwen2.5:3b` answers faithfully, but it often leaves out the `[hash]` citations; the CLI then warns.
- Its explanations can also slip (it once said Rosetta 2 is for running on Intel Macs).
- Use a 7B+ model (`GITWHY_MODEL=qwen2.5:7b`) for answers worth trusting.

Reproduce:

```bash
git clone https://github.com/crewAIInc/crewAI ../crewAI && git -C ../crewAI checkout 2b90117e88
git clone https://github.com/0xzcr/rawr-silicon ../vaelos-silicon && git -C ../vaelos-silicon checkout fc4b6d9c6d
python -m eval.run_eval eval/dev_vaelos.json eval/heldout_crewai.json
```

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'
ollama pull qwen2.5:3b                       # or point GITWHY_LLM_URL at any OpenAI-compatible server
.venv/bin/git-why index ../some-repo         # newest 2000 commits; --limit to change
.venv/bin/git-why search ../some-repo "why do we retry twice?"   # ranked commits, no model needed
.venv/bin/git-why ask ../some-repo "why do we retry twice?"
.venv/bin/git-why line ../some-repo src/pay.py:40-60
.venv/bin/python -m pytest -q tests          # 8 tests, no model needed
```

| variable | default |
|---|---|
| `GITWHY_LLM_URL` | `http://localhost:11434/v1` |
| `GITWHY_MODEL` | `qwen2.5:3b` |

Indexes are written to `.git-why/<repo name>/` in the current directory; the repository itself is never written to.

## Limits

- **Stale index.** The index is not updated incrementally: after new commits, delete `.git-why/<repo>` and index again.
- **Large commits.** Only the first 20 files and 1500 changed characters per file are indexed, so the reason for one line in a 400-file refactor can be missed.
- **Squash-merged history.** If a project squash-merges with one-line messages, there is little *why* to find, and git-why will say the history doesn't explain it.
