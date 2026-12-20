"""The logic behind the public demo, kept free of any web framework.

``DemoService`` answers one question at a time with the same pipeline the CLI
uses, behind two guards that protect the API keys of a public deployment: a
per-visitor hourly limit and a global daily cap. Failures reach the visitor as a
short, generic message; the detail goes to the log, never to the page.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .embeddings import EmbeddingClient
from .errors import AnswerLabError
from .generation import AnsweredQuestion, LLMClient, answer_question
from .retrieval import latest_indexed_spec

__all__ = [
    "MAX_QUESTION_CHARS",
    "RateLimiter",
    "RateLimited",
    "DemoResult",
    "DemoService",
    "sources_rows",
    "load_results_markdown",
]

log = logging.getLogger("answerlab.web")

MAX_QUESTION_CHARS = 400
SNIPPET_CHARS = 420
HOUR = 3600.0
DAY = 86400.0


class RateLimited(Exception):
    """A visitor or the whole demo has used its allowance."""


class RateLimiter:
    """Sliding window limits: ``per_visitor`` per hour and ``global_cap`` per day."""

    def __init__(
        self,
        per_visitor: int = 10,
        global_cap: int = 200,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.per_visitor, self.global_cap, self._clock = per_visitor, global_cap, clock
        self._visitors: dict[str, deque[float]] = defaultdict(deque)
        self._all: deque[float] = deque()
        self._lock = threading.Lock()

    @staticmethod
    def _trim(window: deque[float], now: float, span: float) -> None:
        while window and now - window[0] >= span:
            window.popleft()

    def check(self, visitor: str) -> None:
        """Record one use, or raise :class:`RateLimited` without recording it."""
        with self._lock:
            now = self._clock()
            mine = self._visitors[visitor]
            self._trim(mine, now, HOUR)
            self._trim(self._all, now, DAY)
            if len(self._all) >= self.global_cap:
                raise RateLimited(
                    "The demo has reached its daily limit. Please try again tomorrow."
                )
            if len(mine) >= self.per_visitor:
                raise RateLimited(
                    f"You have used {self.per_visitor} questions this hour. Please try again later."
                )
            mine.append(now)
            self._all.append(now)


@dataclass
class DemoResult:
    """What the page shows for one question."""

    answer: str
    status: str
    sources: list[list[object]] = field(default_factory=list)
    abstained: bool = False


def sources_rows(answered: AnsweredQuestion) -> list[list[object]]:
    """One table row per retrieved passage: ``[#, document, pages, similarity, text]``."""
    rows: list[list[object]] = []
    cited = {citation.reference for citation in answered.citations}
    for chunk in answered.retrieved:
        text = " ".join(chunk.text.split())
        if len(text) > SNIPPET_CHARS:
            text = text[:SNIPPET_CHARS].rstrip() + "…"
        pages = (
            "n/a"
            if chunk.page_start is None
            else str(chunk.page_start)
            if chunk.page_end in (None, chunk.page_start)
            else f"{chunk.page_start}-{chunk.page_end}"
        )
        rows.append(
            [
                f"{chunk.rank}{' ✓ cited' if chunk.rank in cited else ''}",
                chunk.file_name,
                pages,
                round(chunk.similarity, 3),
                text,
            ]
        )
    return rows


class DemoService:
    """One configured pipeline plus the guards a public page needs."""

    def __init__(
        self,
        settings: Settings,
        spec: str | None = None,
        top_k: int = 5,
        limiter: RateLimiter | None = None,
    ) -> None:
        self.settings = settings
        self.spec = spec or latest_indexed_spec(settings.paths)
        if not self.spec:
            raise AnswerLabError("no index found; run 'answerlab index' before starting the demo")
        self.top_k = top_k
        self.limiter = limiter or RateLimiter()
        self.embedding = EmbeddingClient(settings.embedding)
        self.llm = LLMClient(settings.llm)

    def ask(self, question: str, visitor: str) -> DemoResult:
        question = (question or "").strip()
        if not question:
            return DemoResult("Type a question first.", "")
        if len(question) > MAX_QUESTION_CHARS:
            return DemoResult(f"Please keep questions under {MAX_QUESTION_CHARS} characters.", "")
        try:
            self.limiter.check(visitor)
        except RateLimited as exc:
            return DemoResult(str(exc), "rate limited")
        try:
            assert self.spec is not None
            answered = answer_question(
                self.settings.paths, self.embedding, self.llm, self.spec, question, self.top_k
            )
        except AnswerLabError:
            log.exception("question failed")
            return DemoResult(
                "Something went wrong while answering. Please try again in a moment.", "error"
            )
        status = (
            f"{len(answered.retrieved)} passages retrieved · {len(answered.citations)} cited · "
            f"{answered.retrieval_seconds + answered.generation_seconds:.1f}s"
        )
        if answered.invalid_references:
            status += f" · ⚠ cites passages that do not exist: {answered.invalid_references}"
        if answered.abstained:
            return DemoResult(
                "The documents do not contain enough information to answer this question.",
                status,
                sources_rows(answered),
                abstained=True,
            )
        return DemoResult(answered.answer.strip(), status, sources_rows(answered))

    def close(self) -> None:
        self.embedding.close()
        self.llm.close()


def load_results_markdown(root: Path) -> str:
    """The evaluation tab's content: the generated results table, or a pointer to make it."""
    path = root / "results" / "RESULTS.md"
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return "_No evaluation results are bundled with this deployment yet._"
