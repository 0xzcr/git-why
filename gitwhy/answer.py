"""
Write the answer from retrieved commits with a local model, then check its citations.

Any OpenAI-compatible server works; the default is Ollama on this machine, so no key is needed.
"""

import os
import re
from dataclasses import dataclass

import httpx

from gitwhy.retrieve import Hit

BASE_URL = os.getenv("GITWHY_LLM_URL", "http://localhost:11434/v1")
MODEL = os.getenv("GITWHY_MODEL", "qwen2.5:3b")
CITATION = re.compile(r"\[([0-9a-f]{7,40})\]")

SYSTEM = """You explain why code is the way it is, using only the commit history given.
Rules:
- End every sentence with the commit it comes from in square brackets, using the 8-character
  hashes shown, for example: "Retries were capped at two to stop duplicate charges [1a2b3c4d]."
- Use only the commits given. Do not guess at reasons the history does not state.
- If the commits show what changed but not why, say so plainly.
- Be brief: 2 to 5 sentences."""


@dataclass
class Answer:
    text: str
    cited: list[str]      # hashes the answer cites that were in the evidence
    invalid: list[str]    # hashes the answer cites that were NOT in the evidence


def evidence_block(hits: list[Hit]) -> str:
    blocks = [hit_block(hit) for hit in hits]
    return "\n\n".join(blocks)


def hit_block(hit: Hit) -> str:
    diffs = [chunk.text for chunk in hit.evidence if chunk.kind != "message"][:2]
    header = f"[{hit.short}] {hit.date} {hit.subject}"
    messages = [chunk.text for chunk in hit.evidence if chunk.kind == "message"][:1]
    return "\n".join([header, *messages, *diffs])[:2500]


def check_citations(text: str, hits: list[Hit]) -> tuple[list[str], list[str]]:
    """Split the answer's citations into ones backed by the evidence and invented ones."""
    known = {hit.short for hit in hits}
    cited, invalid = [], []
    for found in dict.fromkeys(CITATION.findall(text)):   # unique, in order of appearance
        short = found[:8]
        (cited if short in known else invalid).append(short)
    return cited, invalid


def complete(question: str, evidence: str, code: str = "") -> str:
    current = f"The code as it is now:\n{code}\n\n" if code else ""
    response = httpx.post(
        f"{BASE_URL}/chat/completions",
        json={
            "model": MODEL,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{current}Commits:\n\n{evidence}\n\nQuestion: {question}"},
            ],
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def answer(question: str, hits: list[Hit], code: str = "") -> Answer:
    if not hits:
        return Answer("No commit in the indexed history matches this question.", [], [])
    text = complete(question, evidence_block(hits), code)
    cited, invalid = check_citations(text, hits)
    return Answer(text, cited, invalid)
