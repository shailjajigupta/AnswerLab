"""The claim level faithfulness judge: claims, prompts, parsing, scoring."""

from __future__ import annotations

import json

import pytest
from pydantic import SecretStr

from answerlab.config import LLMConfig, load_settings
from answerlab.evaluation import GenerationMetrics, JudgeClient, judge_answer
from answerlab.evaluation.judge import build_judge_prompt, extract_claims, parse_verdicts
from answerlab.evaluation.records import ClaimVerdict, JudgeResult, RetrievedRef
from conftest import make_case_record
from fake_llm import FakeLLMServer


def ref(rank: int, text: str) -> RetrievedRef:
    return RetrievedRef(
        rank=rank,
        chunk_id=f"c{rank}",
        doc_id="d",
        file_name="report.pdf",
        page_start=rank,
        page_end=rank,
        text=text,
    )


PASSAGES = [
    ref(1, "The company targets net zero emissions by 2040."),
    ref(2, "Water consumption fell by 18 percent in 2021."),
    ref(3, "Headcount reached 4,200 employees."),
]


def test_claims_lose_their_citation_marks_and_keep_their_references() -> None:
    claims = extract_claims("The target is 2040 [1]. Water use fell 18 percent [2][3].")
    assert claims == [("The target is 2040.", [1]), ("Water use fell 18 percent.", [2, 3])]


def test_a_sentence_of_only_a_citation_is_not_a_claim() -> None:
    assert extract_claims("[1].") == []
    assert extract_claims("") == []


def test_prompt_sends_only_cited_passages_when_every_claim_cites() -> None:
    prompt = build_judge_prompt([("Net zero by 2040.", [1])], PASSAGES)
    user = prompt[1]["content"]
    assert "[1] The company targets" in user
    assert "Water consumption" not in user
    assert "cites [1]" in user


def test_prompt_sends_every_passage_when_a_claim_cites_nothing() -> None:
    prompt = build_judge_prompt([("Net zero by 2040.", []), ("Water fell.", [2])], PASSAGES)
    user = prompt[1]["content"]
    assert "Headcount" in user and "Water consumption" in user
    assert "judge against all passages" in user


def test_a_claim_citing_a_missing_passage_is_flagged_in_the_prompt() -> None:
    prompt = build_judge_prompt([("Something.", [9])], PASSAGES)
    assert "do not exist" in prompt[1]["content"]


def test_parse_reads_plain_and_fenced_json() -> None:
    body = {"verdicts": [{"claim": 1, "verdict": "Supported", "reason": " ok "}]}
    assert parse_verdicts(json.dumps(body), 1) == [("supported", "ok")]
    assert parse_verdicts("```json\n" + json.dumps(body) + "\n```", 1) == [("supported", "ok")]


@pytest.mark.parametrize(
    "content",
    [
        "I think claim 1 is supported.",
        "{not json}",
        '{"verdicts": "nope"}',
        '{"verdicts": [{"claim": 5, "verdict": "supported"}]}',
        '{"verdicts": [{"claim": 1, "verdict": "mostly"}]}',
        '{"verdicts": [{"claim": true, "verdict": "supported"}]}',
    ],
)
def test_unparseable_replies_leave_the_verdict_empty(content: str) -> None:
    assert parse_verdicts(content, 1) == [(None, "")]


def test_a_partial_reply_only_fills_the_claims_it_covers() -> None:
    content = '{"verdicts": [{"claim": 2, "verdict": "unsupported", "reason": "no"}]}'
    assert parse_verdicts(content, 2) == [(None, ""), ("unsupported", "no")]


def judge_client(server: FakeLLMServer) -> JudgeClient:
    config = LLMConfig(base_url=server.base_url, model="judge-model", api_key=SecretStr("k"))
    return JudgeClient(config)


def test_a_citation_that_does_not_back_its_claim_scores_as_unfaithful() -> None:
    reply = json.dumps(
        {
            "verdicts": [
                {"claim": 1, "verdict": "supported", "reason": "stated"},
                {"claim": 2, "verdict": "unsupported", "reason": "passage says 18 percent"},
            ]
        }
    )
    server = FakeLLMServer(reply)
    try:
        client = judge_client(server)
        result = judge_answer(
            "Net zero by 2040 [1]. Water use fell 40 percent [2].", PASSAGES, client
        )
        client.close()
    finally:
        server.stop()

    assert result.faithfulness == 0.5
    assert result.has_unsupported_claim is True
    assert result.unparsed == 0
    assert result.model == "judge-model"
    assert len(server.received) == 1  # one request judges the whole answer


def test_unparsed_claims_are_counted_and_excluded_from_the_score() -> None:
    server = FakeLLMServer('{"verdicts": [{"claim": 1, "verdict": "supported"}]}')
    try:
        client = judge_client(server)
        result = judge_answer("A [1]. B [2].", PASSAGES, client)
        client.close()
    finally:
        server.stop()
    assert result.unparsed == 1
    assert result.faithfulness == 1.0


def test_an_answer_with_no_claims_makes_no_request() -> None:
    server = FakeLLMServer("unused")
    try:
        client = judge_client(server)
        result = judge_answer("", PASSAGES, client)
        client.close()
    finally:
        server.stop()
    assert result.claims == []
    assert result.faithfulness is None
    assert server.received == []


def test_metrics_aggregate_the_judge_over_answered_answerable_cases() -> None:
    def judged(*verdicts: str) -> JudgeResult:
        return JudgeResult(claims=[ClaimVerdict(claim="c", verdict=v) for v in verdicts])  # type: ignore[arg-type]

    records = [
        make_case_record("a", rank_of_expected=1, judge=judged("supported", "supported")),
        make_case_record("b", rank_of_expected=1, judge=judged("supported", "unsupported")),
        make_case_record("c", rank_of_expected=1, abstained=True),
        make_case_record("d", rank_of_expected=1),
    ]
    metrics = GenerationMetrics(records).as_dict()
    assert metrics["judge_faithfulness_mean"] == pytest.approx(0.75)
    assert metrics["hallucinated_answer_rate"] == 0.5
    assert metrics["judge_unparsed_rate"] == 0.0


def test_metrics_report_none_when_no_judge_ran() -> None:
    metrics = GenerationMetrics([make_case_record("a", rank_of_expected=1)]).as_dict()
    assert metrics["judge_faithfulness_mean"] is None
    assert metrics["hallucinated_answer_rate"] is None


def test_judge_settings_fall_back_to_the_answering_model(project_root) -> None:
    plain = load_settings(env={}, root=project_root, use_env_file=False)
    assert plain.judge is None and plain.judge_config is plain.llm

    own = load_settings(
        env={
            "ANSWERLAB_LLM_API_KEY": "answer-key",
            "ANSWERLAB_JUDGE_BASE_URL": "https://judge.example/v1",
            "ANSWERLAB_JUDGE_MODEL": "big-judge",
        },
        root=project_root,
        use_env_file=False,
    )
    assert own.judge_config.model == "big-judge"
    assert own.judge_config.api_key is None  # a separate endpoint never borrows the key

    model_only = load_settings(
        env={"ANSWERLAB_LLM_API_KEY": "answer-key", "ANSWERLAB_JUDGE_MODEL": "other"},
        root=project_root,
        use_env_file=False,
    )
    assert model_only.judge_config.base_url == model_only.llm.base_url
    assert model_only.judge_config.api_key is not None
    assert "answer-key" not in json.dumps(model_only.redacted())
