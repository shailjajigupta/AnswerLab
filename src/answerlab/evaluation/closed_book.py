"""Closed-book baseline: how much of the dataset can the model answer with no retrieval?

If a model answers a question correctly without seeing the corpus, that case
cannot show whether retrieval or grounding works. The baseline asks every
answerable question with no passages and compares the reply to the reference
answer by token F1 (a lexical proxy, so read the flagged cases by hand).
"""

from __future__ import annotations

import re
from typing import Any

from ..generation import LLMClient
from .dataset import EvalDataset
from .metrics import compute_token_f1

__all__ = ["CLOSED_BOOK_PROMPT", "run_closed_book", "KNOWS_F1"]

KNOWS_F1 = 0.5
UNKNOWN = "I_DONT_KNOW"

CLOSED_BOOK_PROMPT = (
    "Answer the question in one or two sentences, from your own knowledge only. "
    f"If you do not know, reply exactly {UNKNOWN}."
)


def run_closed_book(dataset: EvalDataset, llm: LLMClient) -> dict[str, Any]:
    """Ask each answerable case without context; report how many the model already knows."""
    rows: list[dict[str, Any]] = []
    for case in dataset.answerable:
        completion = llm.complete(
            [
                {"role": "system", "content": CLOSED_BOOK_PROMPT},
                {"role": "user", "content": case.question},
            ]
        )
        answer = completion.content.strip()
        declined = re.sub(r"[^A-Za-z]", "", answer).upper() == "IDONTKNOW"
        f1 = 0.0 if declined else compute_token_f1(answer, case.expected_answer or "")
        rows.append(
            {
                "case_id": case.id,
                "question": case.question,
                "answer": answer,
                "declined": declined,
                "token_f1": f1,
                "likely_known": f1 >= KNOWS_F1,
            }
        )
    known = sum(1 for row in rows if row["likely_known"])
    return {
        "model": llm.config.model,
        "answerable_cases": len(rows),
        "likely_known_without_retrieval": known,
        "likely_known_share": known / len(rows) if rows else None,
        "rows": rows,
    }
