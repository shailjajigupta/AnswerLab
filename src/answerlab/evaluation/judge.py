"""Claim level faithfulness, judged by an LLM against the passages an answer cites.

The structural ``faithfulness`` metric only checks that a sentence carries a
valid ``[n]`` reference. It cannot tell a supported claim from a hallucination
wearing a citation. This module closes that gap: the answer is split into
claims (its sentences), and a judge model decides for each claim whether the
passages it cites actually support it.

Judging rules:

- A claim that cites passages is judged against those passages only, so a claim
  supported by passage 3 but citing passage 1 counts as unsupported. That is a
  citation error, and the metric treats it as one.
- A claim with no citation is judged against every retrieved passage, so an
  uncited but supported claim is not punished twice (the structural metric
  already reports the missing citation).
- A claim true in the real world but absent from the passages is
  ``unsupported``: faithfulness is about the passages, not about truth.

One request judges all claims of one answer, which keeps the cost at one call
per answered case. Replies that cannot be parsed leave the claim's verdict as
``None``; they are counted, never guessed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

from ..errors import GenerationError
from ..generation import LLMClient, extract_references
from ..text import split_sentences
from .records import ClaimVerdict, JudgeResult, RetrievedRef, Verdict

__all__ = [
    "Verdict",
    "ClaimVerdict",
    "JudgeResult",
    "JudgeClient",
    "extract_claims",
    "build_judge_prompt",
    "parse_verdicts",
    "judge_answer",
]

_VERDICTS = {"supported", "unsupported", "contradicted"}

_CITATION_MARKS = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

JUDGE_SYSTEM_PROMPT = """\
You are a strict fact checking judge for a retrieval augmented question answering system.

You receive numbered source passages and a numbered list of claims taken from an answer.
For each claim decide whether the passages support it.

Verdicts:
- supported: the passages state the claim, or it follows from them directly. Every number,
  date, name and qualifier in the claim must be present in the passages.
- unsupported: the claim adds information the passages do not contain, including facts that
  are true in the real world but absent from the passages, or it changes a number, date,
  name or qualifier.
- contradicted: the passages state something that conflicts with the claim.

Rules:
- Judge a claim only against the passages listed after "cites". When a claim lists no
  passages, judge it against all of them.
- Never use outside knowledge to rescue a claim.
- Reply with JSON only, no prose, in exactly this shape:
  {"verdicts": [{"claim": 1, "verdict": "supported", "reason": "at most 20 words"}]}
  with one entry per claim, in order.
"""


class JudgeClient(LLMClient):
    """The judge's chat client; differs from the answering client only in its error text."""

    key_label = "judge"
    key_env_var = "ANSWERLAB_JUDGE_API_KEY"
    timeout_env_var = "ANSWERLAB_LLM_TIMEOUT_SECONDS"
    endpoint_label = "judge endpoint"


def extract_claims(answer: str) -> list[tuple[str, list[int]]]:
    """The answer's sentences as ``(claim text, cited references)`` pairs.

    Citation marks are removed from the claim text so the judge reads the claim,
    not the bookkeeping. Sentences that were nothing but citation marks vanish.
    """
    claims: list[tuple[str, list[int]]] = []
    for sentence in split_sentences(answer):
        text = _CITATION_MARKS.sub("", sentence)
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"\s+([.,;:!?])", r"\1", text).strip(" -*•\t")
        if text.strip(" .,:;"):
            claims.append((text, sorted(set(extract_references(sentence)))))
    return claims


def build_judge_prompt(
    claims: Sequence[tuple[str, list[int]]], retrieved: Sequence[RetrievedRef]
) -> list[dict[str, str]]:
    """The judge's messages. Only passages the claims cite are sent, unless a claim cites none."""
    available = {position: ref for position, ref in enumerate(retrieved, start=1)}
    if any(not references for _, references in claims):
        needed = sorted(available)
    else:
        needed = sorted({n for _, references in claims for n in references if n in available})
    passages = "\n\n".join(f"[{n}] {available[n].text}" for n in needed) or "(no passages)"
    lines = []
    for index, (text, references) in enumerate(claims, start=1):
        valid = [n for n in references if n in available]
        cites = (
            "".join(f"[{n}]" for n in valid) if valid else "nothing (judge against all passages)"
        )
        if references and not valid:
            cites = "only passages that do not exist (treat as citing nothing)"
        lines.append(f"{index}. {text}  (cites {cites})")
    user = f"Passages:\n\n{passages}\n\nClaims:\n" + "\n".join(lines)
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_verdicts(content: str, claim_count: int) -> list[tuple[Verdict | None, str]]:
    """Read the judge's JSON reply into one ``(verdict, reason)`` per claim.

    Anything missing, malformed or outside the three verdicts becomes
    ``(None, "")`` for that claim; nothing is inferred from prose.
    """
    blank: list[tuple[Verdict | None, str]] = [(None, "")] * claim_count
    text = _JSON_FENCE.sub("", content.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return blank
    try:
        payload = json.loads(text[start : end + 1])
        entries = payload["verdicts"]
    except (ValueError, KeyError, TypeError):
        return blank
    if not isinstance(entries, list):
        return blank
    parsed = list(blank)
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        number, verdict = entry.get("claim"), entry.get("verdict")
        if not isinstance(number, int) or isinstance(number, bool):
            continue
        if not (1 <= number <= claim_count):
            continue
        if not isinstance(verdict, str) or verdict.strip().lower() not in _VERDICTS:
            continue
        reason = entry.get("reason")
        parsed[number - 1] = (
            verdict.strip().lower(),  # type: ignore[assignment]
            reason.strip() if isinstance(reason, str) else "",
        )
    return parsed


def judge_answer(answer: str, retrieved: Sequence[RetrievedRef], client: LLMClient) -> JudgeResult:
    """Judge every claim of ``answer`` with one request.

    A transport failure propagates as :class:`GenerationError`; the caller
    decides whether it costs the case its judge score or the whole run.
    """
    claims = extract_claims(answer)
    if not claims:
        return JudgeResult()
    try:
        completion = client.complete(build_judge_prompt(claims, retrieved))
    except GenerationError:
        raise
    verdicts = parse_verdicts(completion.content, len(claims))
    return JudgeResult(
        model=completion.model or client.config.model,
        claims=[
            ClaimVerdict(claim=text, references=references, verdict=verdict, reason=reason)
            for (text, references), (verdict, reason) in zip(claims, verdicts, strict=True)
        ],
    )
