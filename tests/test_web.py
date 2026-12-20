"""The demo's logic: rate limits, failure handling, what the page shows."""

from __future__ import annotations

import pytest

from answerlab import web
from answerlab.errors import GenerationError
from answerlab.web import DemoService, RateLimited, RateLimiter, load_results_markdown
from conftest import make_answered_question


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_a_visitor_is_limited_per_hour_and_released_afterwards() -> None:
    clock = Clock()
    limiter = RateLimiter(per_visitor=2, global_cap=100, clock=clock)
    limiter.check("a")
    limiter.check("a")
    with pytest.raises(RateLimited, match="this hour"):
        limiter.check("a")
    limiter.check("b")  # another visitor is unaffected
    clock.now = 3601
    limiter.check("a")


def test_the_global_daily_cap_stops_everyone_and_a_refusal_is_not_counted() -> None:
    clock = Clock()
    limiter = RateLimiter(per_visitor=50, global_cap=2, clock=clock)
    limiter.check("a")
    limiter.check("b")
    for _ in range(3):
        with pytest.raises(RateLimited, match="daily limit"):
            limiter.check("c")
    clock.now = 86401
    limiter.check("c")


@pytest.fixture
def service(settings, paths):
    demo = DemoService(settings, spec="small-500", top_k=3, limiter=RateLimiter(per_visitor=3))
    yield demo
    demo.close()


def test_an_answer_comes_back_with_its_sources_and_marks_the_cited_ones(
    service: DemoService, monkeypatch: pytest.MonkeyPatch
) -> None:
    answered = make_answered_question(
        "Net zero by 2040 [1].", ["net zero by 2040", "water use fell"], citation_reference=1
    )
    monkeypatch.setattr(web, "answer_question", lambda *args: answered)
    result = service.ask("When is net zero?", "visitor")
    assert result.answer == "Net zero by 2040 [1]."
    assert [row[0] for row in result.sources] == ["1 ✓ cited", "2"]
    assert result.sources[0][1:3] == ["report.pdf", "1"]
    assert "2 passages retrieved" in result.status and not result.abstained


def test_an_abstention_is_shown_as_a_plain_statement_not_the_marker(
    service: DemoService, monkeypatch: pytest.MonkeyPatch
) -> None:
    answered = make_answered_question("INSUFFICIENT_CONTEXT", ["unrelated"]).model_copy(
        update={"abstained": True}
    )
    monkeypatch.setattr(web, "answer_question", lambda *args: answered)
    result = service.ask("Who won in 1998?", "visitor")
    assert result.abstained and "INSUFFICIENT_CONTEXT" not in result.answer
    assert "do not contain enough information" in result.answer


def test_a_backend_failure_is_generic_for_the_visitor(
    service: DemoService, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object) -> None:
        raise GenerationError("401 from api.example.com with key sk-secret")

    monkeypatch.setattr(web, "answer_question", boom)
    result = service.ask("anything?", "visitor")
    assert result.status == "error"
    assert "sk-secret" not in result.answer and "example.com" not in result.answer


def test_empty_overlong_and_rate_limited_questions_never_reach_the_model(
    service: DemoService, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []
    monkeypatch.setattr(web, "answer_question", lambda *a: calls.append(a))
    assert service.ask("   ", "v").answer == "Type a question first."
    assert "under" in service.ask("x" * 500, "v").answer
    service.limiter = RateLimiter(per_visitor=0)
    assert service.ask("fine?", "v").status == "rate limited"
    assert calls == []


def test_the_service_refuses_to_start_without_an_index(settings, paths) -> None:
    from answerlab.errors import AnswerLabError

    with pytest.raises(AnswerLabError, match="no index"):
        DemoService(settings)


def test_the_results_tab_reads_the_generated_table_or_explains_its_absence(project_root) -> None:
    assert "No evaluation results" in load_results_markdown(project_root)
    (project_root / "results").mkdir()
    (project_root / "results" / "RESULTS.md").write_text("# Results\n| a |", encoding="utf-8")
    assert load_results_markdown(project_root).startswith("# Results")


def test_the_page_builds_and_wires_its_handlers(service: DemoService) -> None:
    gradio = pytest.importorskip("gradio")
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "demo_app", Path(__file__).resolve().parent.parent / "app.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    demo = module.build_demo(service)
    assert isinstance(demo, gradio.Blocks)
