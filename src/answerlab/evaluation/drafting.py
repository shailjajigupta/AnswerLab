"""Drafting evaluation cases from the corpus, with the verbatim check enforced.

A model writes the question, the reference answer and the supporting sentence
from one chunk. A draft is kept only when the supporting sentence is found
verbatim (whitespace aside) in that chunk, so the retrieval target is real.
Drafts are marked ``DRAFT:`` in their notes and ``evaluate`` warns while any
remain: a human must read each one, fix or delete it, and remove the marker.

Unanswerable drafts are only suggestions. A model cannot know the corpus does
not answer a question, so every one must be checked by searching the corpus.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from ..generation import LLMClient
from ..paths import ProjectPaths
from ..store import list_documents, load_chunks, read_manifest

__all__ = ["DRAFT_MARKER", "draft_cases", "parse_json_object", "is_verbatim"]

DRAFT_MARKER = "DRAFT:"
MIN_CHUNK_TOKENS = 120
_CONTEXT_WORDS = re.compile(
    r"\b(the (passage|text|document|excerpt|paragraph|section|context)|this (passage|text|document|"
    r"excerpt|paragraph|section)|above|following)\b",
    re.IGNORECASE,
)

ANSWERABLE_PROMPT = """\
You write evaluation questions for a document search system.
From the passage, write ONE question a user could ask without having seen the passage.
Rules:
- The question must be self-contained and specific: name the subject, never say "the passage",
  "the document", "this section" or similar.
- The answer must be stated in the passage, not inferred.
- expected_text must be ONE sentence copied exactly, character for character, from the passage.
- Prefer questions about concrete facts: numbers, dates, names, thresholds, requirements.
Reply with JSON only: {"question": "...", "expected_answer": "...", "expected_text": "..."}
If the passage holds nothing concrete worth asking, reply {"skip": true}.
"""

UNANSWERABLE_PROMPT = """\
You write evaluation questions for a document search system. Below are the titles of the
documents in its corpus. Write {n} questions in the same general domain that sound natural but
that these documents almost certainly do NOT answer (events, figures or products outside their
scope). Reply with JSON only: {{"questions": ["...", "..."]}}
"""


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def is_verbatim(expected_text: str, chunk_text: str) -> bool:
    """True when the sentence appears in the chunk, ignoring whitespace and case."""
    needle = _normalise(expected_text)
    return len(needle) >= 20 and needle in _normalise(chunk_text)


def parse_json_object(content: str) -> dict[str, Any] | None:
    """The first JSON object in a model reply, or None."""
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        payload = json.loads(content[start : end + 1])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def draft_cases(
    paths: ProjectPaths,
    llm: LLMClient,
    spec_name: str,
    per_doc: int = 3,
    unanswerable: int = 8,
    seed: int = 7,
) -> dict[str, Any]:
    """Draft cases for every ingested document; return the dataset payload and drop stats."""
    rng = random.Random(seed)
    file_names = {
        entry["doc_id"]: entry["file_name"] for entry in read_manifest(paths)["documents"]
    }
    cases: list[dict[str, Any]] = []
    dropped = {"not_verbatim": 0, "context_dependent": 0, "skipped": 0, "unparsed": 0}
    for doc_id in list_documents(paths):
        chunks = [
            c for c in load_chunks(paths, spec_name, doc_id) if c.token_count >= MIN_CHUNK_TOKENS
        ]
        rng.shuffle(chunks)
        kept = 0
        for chunk in chunks:
            if kept >= per_doc:
                break
            completion = llm.complete(
                [
                    {"role": "system", "content": ANSWERABLE_PROMPT},
                    {"role": "user", "content": f"Passage:\n\n{chunk.text}"},
                ]
            )
            draft = parse_json_object(completion.content)
            if draft is None:
                dropped["unparsed"] += 1
                continue
            if draft.get("skip"):
                dropped["skipped"] += 1
                continue
            question = str(draft.get("question", "")).strip()
            answer = str(draft.get("expected_answer", "")).strip()
            evidence = str(draft.get("expected_text", "")).strip()
            if not (question and answer and evidence):
                dropped["unparsed"] += 1
                continue
            if _CONTEXT_WORDS.search(question):
                dropped["context_dependent"] += 1
                continue
            if not is_verbatim(evidence, chunk.text):
                dropped["not_verbatim"] += 1
                continue
            pages = f"page {chunk.page_start}" if chunk.page_start is not None else "no page info"
            cases.append(
                {
                    "id": f"q{len(cases) + 1:03d}",
                    "question": question,
                    "expected_answer": answer,
                    "expected_doc": file_names.get(doc_id, chunk.source.file_name),
                    "expected_text": evidence,
                    "answerable": True,
                    "notes": f"{DRAFT_MARKER} generated from chunk {chunk.chunk_id} ({pages}); "
                    "verify the answer against the source, then remove this marker.",
                }
            )
            kept += 1
    if unanswerable:
        titles = "\n".join(f"- {name}" for name in sorted(set(file_names.values())))
        completion = llm.complete(
            [
                {"role": "system", "content": UNANSWERABLE_PROMPT.format(n=unanswerable)},
                {"role": "user", "content": titles},
            ]
        )
        payload = parse_json_object(completion.content) or {}
        for question in payload.get("questions", [])[:unanswerable]:
            if isinstance(question, str) and question.strip():
                cases.append(
                    {
                        "id": f"q{len(cases) + 1:03d}",
                        "question": question.strip(),
                        "answerable": False,
                        "notes": f"{DRAFT_MARKER} suggested out-of-corpus question; search the "
                        "corpus to confirm it is really unanswerable, then remove this marker.",
                    }
                )
    return {"version": "2.0.0-draft", "cases": cases, "_dropped": dropped}
