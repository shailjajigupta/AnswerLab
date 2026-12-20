"""Calibration, failure buckets, the results report, the closed-book baseline and drafting."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from pydantic import SecretStr

from answerlab.config import LLMConfig
from answerlab.evaluation import EvalCase, EvalDataset, write_run_file
from answerlab.evaluation.calibration import export_labelling_sheet, score_labels
from answerlab.evaluation.closed_book import run_closed_book
from answerlab.evaluation.drafting import is_verbatim, parse_json_object
from answerlab.evaluation.failures import build_failure_report, classify_record
from answerlab.evaluation.records import ClaimVerdict, JudgeResult, RetrievedRef
from answerlab.evaluation.report import collect_rows, render_markdown, write_report
from answerlab.evaluation.runner import RunConfig, RunSummary
from answerlab.generation import LLMClient
from conftest import make_case_record
from fake_llm import FakeLLMServer


def judged_record(case_id: str, verdicts: list[str]):
    return make_case_record(
        case_id,
        rank_of_expected=1,
        answer="x",
        retrieved=[
            RetrievedRef(
                rank=1,
                chunk_id="c1",
                doc_id="d",
                file_name="report.pdf",
                page_start=1,
                page_end=1,
                text="passage one",
            )
        ],
        judge=JudgeResult(
            claims=[
                ClaimVerdict(claim=f"claim {i}", references=[1], verdict=v)  # type: ignore[arg-type]
                for i, v in enumerate(verdicts)
            ]
        ),
    )


def test_the_labelling_sheet_carries_cited_passages_and_blank_human_verdicts() -> None:
    rows = export_labelling_sheet([judged_record("a", ["supported", "unsupported"])], 10)
    assert len(rows) == 2
    assert all(row["human_verdict"] is None for row in rows)
    assert rows[0]["cited_passages"] == {"1": "passage one"}


def test_the_sheet_sampling_is_reproducible_and_capped() -> None:
    records = [judged_record(f"c{i}", ["supported"] * 3) for i in range(10)]
    assert export_labelling_sheet(records, 5, seed=1) == export_labelling_sheet(records, 5, seed=1)
    assert len(export_labelling_sheet(records, 5)) == 5


def test_scoring_reports_agreement_kappa_and_the_direction_of_errors() -> None:
    rows = [
        {"human_verdict": "supported", "judge_verdict": "supported"},
        {"human_verdict": "supported", "judge_verdict": "supported"},
        {"human_verdict": "unsupported", "judge_verdict": "unsupported"},
        {"human_verdict": "unsupported", "judge_verdict": "supported"},  # judge too lenient
        {"human_verdict": "supported", "judge_verdict": "unsupported"},  # judge too strict
        {"human_verdict": None, "judge_verdict": "supported"},  # unlabelled, ignored
    ]
    result = score_labels(rows)
    assert result["labelled"] == 5
    assert result["agreement"] == pytest.approx(0.6)
    assert result["judge_too_lenient"] == 1 and result["judge_too_strict"] == 1
    assert result["cohen_kappa"] == pytest.approx(0.1666, abs=1e-3)


def test_scoring_an_empty_sheet_is_not_a_number() -> None:
    result = score_labels([{"human_verdict": None, "judge_verdict": "supported"}])
    assert result["labelled"] == 0 and result["agreement"] is None


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"error": "boom"}, ["error"]),
        ({"rank_of_expected": None, "answer": "x"}, ["retrieval_miss"]),
        ({"rank_of_expected": 2, "abstained": True}, ["false_abstention"]),
        ({"rank_of_expected": None, "abstained": True}, ["retrieval_miss"]),
        ({"rank_of_expected": 1, "answer": "x", "cited_expected": False}, ["wrong_chunk_cited"]),
        (
            {
                "rank_of_expected": 1,
                "answer": "x",
                "cited_expected": True,
                "invalid_references": [7],
            },
            ["invalid_citation"],
        ),
        (
            {"rank_of_expected": 1, "answer": "x", "cited_expected": True, "token_f1": 0.1},
            ["low_overlap"],
        ),
        (
            {"rank_of_expected": 1, "answer": "x", "cited_expected": True, "token_f1": 0.9},
            [],
        ),
    ],
)
def test_failures_are_attributed_to_the_earliest_broken_stage(overrides, expected) -> None:
    assert classify_record(make_case_record("a", **overrides)) == expected


def test_unanswerable_cases_fail_only_by_answering() -> None:
    assert classify_record(make_case_record("u", answerable=False, answer="x")) == [
        "should_have_abstained"
    ]
    assert classify_record(make_case_record("u", answerable=False, abstained=True)) == []


def test_an_unsupported_claim_is_a_hallucination_even_when_the_right_chunk_is_cited() -> None:
    record = judged_record("h", ["supported", "unsupported"])
    record.cited_expected = True
    record.token_f1 = 0.8
    assert classify_record(record) == ["hallucination"]


def test_the_failure_report_counts_primary_buckets_and_names_the_cases() -> None:
    records = [
        make_case_record("ok", rank_of_expected=1, answer="x", cited_expected=True, token_f1=0.9),
        make_case_record("miss", rank_of_expected=None, answer="a wrong answer"),
        make_case_record("abst", rank_of_expected=1, abstained=True),
    ]
    report = build_failure_report("run-1", records)
    assert "2 of 3 cases raised" in report
    assert "| retrieval_miss | 1 |" in report and "| false_abstention | 1 |" in report
    assert "**miss**" in report and "**abst**" in report and "**ok**" not in report


def save_run(paths, records, **config) -> None:
    now = datetime.now(UTC)
    settings = {
        "spec": "small-500",
        "top_k": 5,
        "embedding_model": "embed",
        "llm_model": "answerer",
        "dataset_path": "d.json",
        "judge_model": "judge",
    } | config
    summary = RunSummary(
        run_id=f"run-{settings['spec']}-k{settings['top_k']}",
        started_at=now,
        finished_at=now,
        config=RunConfig(**settings),
        total_cases=len(records),
        errors=0,
    )
    write_run_file(paths, records, summary)


def test_the_report_has_one_row_per_run_with_hit_rate_and_judge_columns(paths) -> None:
    records = [
        make_case_record("a", rank_of_expected=1, answer="x", cited_expected=True, token_f1=0.5),
        make_case_record("b", rank_of_expected=None, answer="y"),
    ]
    save_run(paths, records)
    save_run(paths, records, spec="large-1200", top_k=3)

    rows = collect_rows(paths)
    assert [(r["spec"], r["top_k"]) for r in rows] == [("large-1200", 3), ("small-500", 5)]
    assert rows[1]["hit"] == 0.5

    markdown, written = write_report(paths)
    assert "Hit@K" in markdown and "Faithfulness (judge)" in markdown
    assert "`judge`" in markdown
    assert len(written) == 3
    assert (paths.root / "results" / "runs" / "run-small-500-k5.json").is_file()
    assert (paths.root / "results" / "results.csv").read_text().startswith("chunking,K,Hit@K")


def test_an_empty_report_says_what_to_run() -> None:
    assert "answerlab experiment" in render_markdown([])


def test_closed_book_counts_questions_the_model_answers_without_retrieval() -> None:
    dataset = EvalDataset(
        cases=[
            EvalCase(
                id="q1",
                question="Capital of France?",
                expected_answer="Paris is the capital",
                expected_doc="a.pdf",
            ),
            EvalCase(
                id="q2",
                question="Internal policy limit?",
                expected_answer="Forty two units",
                expected_doc="a.pdf",
            ),
            EvalCase(id="u1", question="Unrelated?", answerable=False),
        ]
    )
    server = FakeLLMServer(["Paris is the capital", "I_DONT_KNOW"])
    try:
        client = LLMClient(LLMConfig(base_url=server.base_url, model="m", api_key=SecretStr("k")))
        result = run_closed_book(dataset, client)
        client.close()
    finally:
        server.stop()
    assert result["answerable_cases"] == 2
    assert result["likely_known_without_retrieval"] == 1
    assert [row["declined"] for row in result["rows"]] == [False, True]
    assert "passages" not in json.dumps(server.received)  # the model saw no context


def test_verbatim_check_ignores_whitespace_and_case_but_not_wording() -> None:
    chunk = "The board  met in\nMarch and approved the Net-Zero plan for 2040 emissions."
    assert is_verbatim("the board met in march and approved the net-zero plan", chunk)
    assert not is_verbatim("the board approved the plan in march", chunk)
    assert not is_verbatim("too short", chunk)


def test_model_json_is_found_inside_prose_and_rejected_when_broken() -> None:
    assert parse_json_object('Sure! {"question": "q"} hope that helps') == {"question": "q"}
    assert parse_json_object("no json here") is None
    assert parse_json_object("{broken") is None


# --- runner wiring and dataset drafting -------------------------------------------------


def test_the_runner_judges_answered_cases_and_survives_a_judge_outage(
    paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from answerlab.errors import GenerationError
    from answerlab.evaluation import run_evaluation
    from answerlab.evaluation import runner as runner_module
    from conftest import make_answered_question

    answers = {
        "q1?": make_answered_question("Net zero by 2040 [1].", ["net zero by 2040"], 1),
        "q2?": make_answered_question("INSUFFICIENT_CONTEXT", ["unrelated"]),
    }
    answers["q2?"] = answers["q2?"].model_copy(update={"abstained": True})
    monkeypatch.setattr(runner_module, "answer_question", lambda *args: answers[args[4]])
    dataset = EvalDataset(
        cases=[
            EvalCase(id="a", question="q1?", expected_answer="2040", expected_doc="report.pdf"),
            EvalCase(id="b", question="q2?", answerable=False),
        ]
    )
    embed = SimpleNamespace(config=SimpleNamespace(model="embed"))
    llm = SimpleNamespace(config=SimpleNamespace(model="answerer"))

    class Judge:
        config = SimpleNamespace(model="judge")

        def __init__(self, fail: bool) -> None:
            self.fail, self.calls = fail, 0

        def complete(self, messages):
            self.calls += 1
            if self.fail:
                raise GenerationError("judge endpoint down")
            return SimpleNamespace(
                content='{"verdicts": [{"claim": 1, "verdict": "supported", "reason": "ok"}]}',
                model="judge",
            )

    working = Judge(fail=False)
    records, summary = run_evaluation(
        paths, embed, llm, dataset, paths.eval_dir / "d.json", "small-500", 3, judge_client=working
    )
    assert working.calls == 1  # the abstained case is never judged
    assert records[0].judge is not None and records[0].judge.faithfulness == 1.0
    assert records[1].judge is None
    assert summary.config.judge_model == "judge"

    broken = Judge(fail=True)
    records, summary = run_evaluation(
        paths, embed, llm, dataset, paths.eval_dir / "d.json", "small-500", 3, judge_client=broken
    )
    assert summary.errors == 0  # a judge outage is not a case error
    assert records[0].judge is None and "judge endpoint down" in (records[0].judge_error or "")


def test_drafting_keeps_only_verbatim_self_contained_cases_and_marks_them(paths) -> None:
    from answerlab.evaluation.drafting import DRAFT_MARKER, draft_cases
    from answerlab.models import Chunk
    from answerlab.store import write_chunks, write_manifest
    from conftest import make_document

    document = make_document("policy.pdf", ["x"])
    write_manifest(paths, [document])
    text = "The retention period for audit logs is ninety days under the policy. " * 3
    chunks = [
        Chunk(
            chunk_id=f"policy-c{i}",
            doc_id=document.doc_id,
            ordinal=i,
            text=text,
            token_count=200,
            char_start=0,
            char_end=len(text),
            page_start=i + 1,
            page_end=i + 1,
            content_hash=f"h{i}",
            source=document.source,
        )
        for i in range(3)
    ]
    write_chunks(paths, "small-500", document.doc_id, chunks)
    (paths.extracted_dir / f"{document.doc_id}.json").write_text(
        document.model_dump_json(), encoding="utf-8"
    )

    good = {
        "question": "How long are audit logs retained?",
        "expected_answer": "Ninety days.",
        "expected_text": "The retention period for audit logs is ninety days under the policy.",
    }
    invented = good | {"expected_text": "Audit logs are kept for one full year without exception."}
    vague = good | {"question": "What does the passage say about retention?"}
    server = FakeLLMServer(
        [json.dumps(good), json.dumps(invented), json.dumps(vague), '{"questions": ["Who won?"]}']
    )
    try:
        client = LLMClient(LLMConfig(base_url=server.base_url, model="m", api_key=SecretStr("k")))
        payload = draft_cases(paths, client, "small-500", per_doc=3, unanswerable=1)
        client.close()
    finally:
        server.stop()

    cases = payload["cases"]
    assert [c["answerable"] for c in cases] == [True, False]
    assert cases[0]["expected_doc"] == "policy.pdf"
    assert cases[0]["expected_text"] == good["expected_text"]
    assert all(c["notes"].startswith(DRAFT_MARKER) for c in cases)
    assert payload["_dropped"]["not_verbatim"] == 1
    assert payload["_dropped"]["context_dependent"] == 1
