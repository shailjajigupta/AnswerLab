"""Calibrating the faithfulness judge against human labels.

An LLM judge is only a measurement if it agrees with people. ``export`` writes
a sheet of judged claims (with the passages they cite) for a human to label;
``score`` reads the labelled sheet and reports agreement and Cohen's kappa
between the judge and the human, collapsed to supported versus not supported.
Report the numbers next to the faithfulness scores, whatever they are.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from .records import CaseRecord

__all__ = ["export_labelling_sheet", "score_labels", "HUMAN_VERDICTS"]

HUMAN_VERDICTS = {"supported", "unsupported", "contradicted"}
PASSAGE_CHAR_LIMIT = 1500


def export_labelling_sheet(
    records: Sequence[CaseRecord], sample_size: int = 30, seed: int = 7
) -> list[dict[str, Any]]:
    """Sample judged claims into rows a human can label.

    The judge's verdict is included for convenience after labelling; label
    first, without looking, to keep the comparison honest.
    """
    pool: list[dict[str, Any]] = []
    for record in records:
        if record.judge is None:
            continue
        for index, claim in enumerate(record.judge.claims):
            if claim.verdict is None:
                continue
            passages = {
                n: record.retrieved[n - 1].text[:PASSAGE_CHAR_LIMIT]
                for n in claim.references
                if 1 <= n <= len(record.retrieved)
            } or {ref.rank: ref.text[:PASSAGE_CHAR_LIMIT] for ref in record.retrieved}
            pool.append(
                {
                    "case_id": record.case_id,
                    "claim_index": index,
                    "question": record.question,
                    "claim": claim.claim,
                    "cited_passages": {str(k): v for k, v in passages.items()},
                    "judge_verdict": claim.verdict,
                    "human_verdict": None,
                }
            )
    random.Random(seed).shuffle(pool)
    return pool[:sample_size]


def _kappa(pairs: Sequence[tuple[bool, bool]]) -> float | None:
    total = len(pairs)
    if not total:
        return None
    observed = sum(1 for a, b in pairs if a == b) / total
    a_yes = sum(1 for a, _ in pairs if a) / total
    b_yes = sum(1 for _, b in pairs if b) / total
    expected = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    if expected == 1:
        return 1.0 if observed == 1 else None
    return (observed - expected) / (1 - expected)


def score_labels(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Agreement between judge and human over the rows a human has labelled."""
    pairs: list[tuple[bool, bool]] = []  # (human says supported, judge says supported)
    for row in rows:
        human = row.get("human_verdict")
        if human not in HUMAN_VERDICTS:
            continue
        pairs.append((human == "supported", row.get("judge_verdict") == "supported"))
    n = len(pairs)
    both_yes = sum(1 for h, j in pairs if h and j)
    both_no = sum(1 for h, j in pairs if not h and not j)
    judge_too_lenient = sum(1 for h, j in pairs if not h and j)
    judge_too_strict = sum(1 for h, j in pairs if h and not j)
    return {
        "labelled": n,
        "agreement": (both_yes + both_no) / n if n else None,
        "cohen_kappa": _kappa(pairs),
        "judge_too_lenient": judge_too_lenient,
        "judge_too_strict": judge_too_strict,
        "both_supported": both_yes,
        "both_not_supported": both_no,
    }
