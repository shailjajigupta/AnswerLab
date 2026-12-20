"""Failure analysis: why each case failed, bucketed from the saved run.

The one page write-up is only as good as its evidence. This module assigns
every failed case one primary bucket (the earliest stage that broke) and keeps
the secondary flags, so the write-up can say "9 of 14 failures were retrieval
misses" and link each claim to concrete case ids.

Buckets, in the order a failure is attributed (earliest stage first):

``error``                run failed before an answer existed
``retrieval_miss``       the expected passage never reached the top K
``false_abstention``     the passage was retrieved but the model abstained
``wrong_chunk_cited``    the passage was retrieved but the answer did not cite it
``hallucination``        a claim is unsupported by the passages it cites (judge)
``invalid_citation``     the answer cites passages that do not exist
``should_have_abstained`` an unanswerable question got an answer
``low_overlap``          cited the right passage but the answer barely matches the
                         reference (a lexical flag; read the answer before blaming it)
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from .records import CaseRecord

__all__ = ["BUCKETS", "classify_record", "build_failure_report"]

BUCKETS = (
    "error",
    "retrieval_miss",
    "false_abstention",
    "wrong_chunk_cited",
    "hallucination",
    "invalid_citation",
    "should_have_abstained",
    "low_overlap",
)
LOW_OVERLAP_F1 = 0.3


def classify_record(record: CaseRecord) -> list[str]:
    """Every failure flag of one record, earliest stage first. Empty means it passed."""
    if record.error:
        return ["error"]
    flags: list[str] = []
    if not record.answerable:
        if not record.abstained:
            flags.append("should_have_abstained")
        return flags
    retrieved = record.rank_of_expected is not None
    if record.expected_text and not retrieved:
        flags.append("retrieval_miss")
    if record.abstained:
        if retrieved:
            flags.append("false_abstention")
        return flags
    if record.expected_text and retrieved and not record.cited_expected:
        flags.append("wrong_chunk_cited")
    if record.judge is not None and record.judge.has_unsupported_claim:
        flags.append("hallucination")
    if record.invalid_references:
        flags.append("invalid_citation")
    if (
        record.cited_expected
        and record.token_f1 is not None
        and record.token_f1 < LOW_OVERLAP_F1
        and "hallucination" not in flags
    ):
        flags.append("low_overlap")
    return flags


def build_failure_report(
    run_id: str, records: Sequence[CaseRecord], examples_per_bucket: int = 3
) -> str:
    """A markdown failure breakdown with the case ids behind each number."""
    classified = [(record, classify_record(record)) for record in records]
    failed = [(record, flags) for record, flags in classified if flags]
    primary = Counter(flags[0] for _, flags in failed)
    lines = [
        f"# Failure analysis for run `{run_id}`",
        "",
        f"{len(failed)} of {len(records)} cases raised at least one flag "
        f"({len(records) - len(failed)} clean).",
        "",
        "| Primary bucket | Cases |",
        "| --- | ---: |",
    ]
    for bucket in BUCKETS:
        if primary[bucket]:
            lines.append(f"| {bucket} | {primary[bucket]} |")
    lines.append("")
    for bucket in BUCKETS:
        members = [(r, f) for r, f in failed if f[0] == bucket]
        if not members:
            continue
        lines += [f"## {bucket} ({len(members)})", ""]
        for record, flags in members[:examples_per_bucket]:
            extra = f" (also: {', '.join(flags[1:])})" if len(flags) > 1 else ""
            answer = (record.answer or record.error or "").replace("\n", " ")[:220]
            lines.append(f"- **{record.case_id}** {record.question}{extra}")
            lines.append(f"  - answer: {answer}")
            if record.expected_doc:
                lines.append(
                    f"  - expected in {record.expected_doc}; "
                    f"retrieved rank: {record.rank_of_expected or 'not retrieved'}"
                )
        if len(members) > examples_per_bucket:
            rest = ", ".join(r.case_id for r, _ in members[examples_per_bucket:])
            lines.append(f"- also: {rest}")
        lines.append("")
    lines += [
        "_Buckets are attributed automatically. Read the saved answers before writing "
        "the root cause: a flag says where a case broke, not why._",
        "",
    ]
    return "\n".join(lines)
