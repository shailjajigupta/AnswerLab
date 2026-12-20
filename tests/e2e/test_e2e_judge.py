"""End to end: evaluate --judge, then report, failures and calibrate over fake servers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_e2e_evaluate import (
    ANSWER,
    _dataset,
    _make_project,
    _prepare,
    _wire_llm,
    embeddings,  # noqa: F401  (fixture used via usefixtures)
)

from answerlab.cli import main

JUDGE_REPLY = json.dumps(
    {"verdicts": [{"claim": 1, "verdict": "supported", "reason": "passage states 2040"}]}
)


@pytest.mark.usefixtures("embeddings")
def test_judged_evaluation_flows_into_report_failures_and_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    root = _make_project(tmp_path)
    _prepare(root, tmp_path, capsys)
    dataset = _dataset(root, tmp_path)
    # q01 answer, q01 judge verdict, q02 abstains (an abstention is never judged)
    server = _wire_llm(monkeypatch, [ANSWER, JUDGE_REPLY, "INSUFFICIENT_CONTEXT"])
    try:
        code = main(
            ["--root", str(root), "evaluate", "--dataset", str(dataset), "--judge", "--json"]
        )
        assert code == 0
        payload = json.loads(capsys.readouterr().out)
    finally:
        server.stop()

    generation = payload["generation"]
    assert generation["judge_faithfulness_mean"] == 1.0
    assert generation["hallucinated_answer_rate"] == 0.0
    assert generation["abstention_rate_unanswerable"] == 1.0
    assert len(server.received) == 3
    assert "Claims:" in server.received[1]["messages"][1]["content"]

    assert main(["--root", str(root), "report"]) == 0
    table = (root / "results" / "RESULTS.md").read_text(encoding="utf-8")
    assert "Hit@K" in table and "Faithfulness (judge)" in table
    assert len(list((root / "results" / "runs").glob("*.json"))) == 1
    capsys.readouterr()

    out = root / "results" / "failures.md"
    assert main(["--root", str(root), "failures", "--out", str(out)]) == 0
    assert "Failure analysis for run" in out.read_text(encoding="utf-8")
    capsys.readouterr()

    labels = root / "data" / "eval" / "judge_labels.json"
    assert main(["--root", str(root), "calibrate", "--export", "5"]) == 0
    sheet = json.loads(labels.read_text(encoding="utf-8"))
    assert len(sheet["rows"]) == 1 and sheet["rows"][0]["human_verdict"] is None
    sheet["rows"][0]["human_verdict"] = "supported"
    labels.write_text(json.dumps(sheet), encoding="utf-8")
    capsys.readouterr()
    assert main(["--root", str(root), "calibrate", "--score"]) == 0
    scored = json.loads(capsys.readouterr().out)
    assert scored["labelled"] == 1 and scored["agreement"] == 1.0
