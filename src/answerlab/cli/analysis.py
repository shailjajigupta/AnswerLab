"""Analysis commands: report, failures, calibrate, closed-book, draft-dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..config import Settings
from ..errors import EvaluationError
from ..evaluation import list_run_files, load_eval_dataset, read_run_file
from ..evaluation.calibration import export_labelling_sheet, score_labels
from ..evaluation.closed_book import run_closed_book
from ..evaluation.drafting import draft_cases
from ..evaluation.failures import build_failure_report
from ..evaluation.report import write_report
from ..generation import LLMClient
from ..store import write_json
from .common import dataset_path, resolve_chunk_spec_name


def add_analysis_parsers(sub: argparse._SubParsersAction) -> None:
    sub.add_parser("report", help="write the results table (results/RESULTS.md and .csv)")

    failures = sub.add_parser("failures", help="bucket the failed cases of a saved run")
    failures.add_argument("--run", default=None, help="run id (default: the latest run)")
    failures.add_argument("--out", type=Path, default=None, help="write the report to this file")

    calibrate = sub.add_parser("calibrate", help="measure how well the judge agrees with a human")
    mode = calibrate.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=int, metavar="N", help="write N judged claims to label")
    mode.add_argument("--score", action="store_true", help="score the labelled sheet")
    calibrate.add_argument("--run", default=None, help="run id (default: the latest judged run)")
    calibrate.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="labelling sheet (default: data/eval/judge_labels.json)",
    )

    closed = sub.add_parser(
        "closed-book", help="ask the dataset with no retrieval, to see what the model already knows"
    )
    closed.add_argument("--dataset", type=Path, default=None, help="evaluation dataset JSON")

    draft = sub.add_parser("draft-dataset", help="draft eval cases from the corpus for review")
    draft.add_argument("--spec", default=None, help="chunking configuration to draw chunks from")
    draft.add_argument("--per-doc", type=int, default=3, help="cases to draft per document")
    draft.add_argument("--unanswerable", type=int, default=8, help="out-of-corpus questions")
    draft.add_argument("--seed", type=int, default=7)
    draft.add_argument(
        "--out", type=Path, default=None, help="default: data/eval/dataset.draft.json"
    )


def _pick_run(settings: Settings, run_id: str | None, judged_only: bool = False) -> Path:
    files = list_run_files(settings.paths)
    if run_id:
        matches = [f for f in files if f.stem == run_id]
        if not matches:
            raise EvaluationError(f"no saved run with id {run_id!r}")
        return matches[0]
    for run_file in reversed(files):
        if not judged_only:
            return run_file
        _, records = read_run_file(run_file)
        if any(record.judge for record in records):
            return run_file
    raise EvaluationError(
        "no judged run found; run 'answerlab evaluate --judge' first"
        if judged_only
        else "no saved runs; run 'answerlab evaluate' first"
    )


def _cmd_report(args: argparse.Namespace, settings: Settings) -> int:
    markdown, written = write_report(settings.paths)
    print(markdown)
    for path in written:
        print(f"wrote {path}", file=sys.stderr)
    return 0


def _cmd_failures(args: argparse.Namespace, settings: Settings) -> int:
    run_file = _pick_run(settings, args.run)
    summary, records = read_run_file(run_file)
    report = build_failure_report(summary.run_id, records)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    print(report)
    return 0


def _cmd_calibrate(args: argparse.Namespace, settings: Settings) -> int:
    labels = args.labels or settings.paths.eval_dir / "judge_labels.json"
    if args.export:
        run_file = _pick_run(settings, args.run, judged_only=True)
        summary, records = read_run_file(run_file)
        rows = export_labelling_sheet(records, sample_size=args.export)
        write_json(
            labels,
            {"run_id": summary.run_id, "judge_model": summary.config.judge_model, "rows": rows},
        )
        print(
            f"wrote {len(rows)} claims to {labels}\n"
            "fill in human_verdict (supported | unsupported | contradicted) for each row "
            "BEFORE looking at judge_verdict, then run: answerlab calibrate --score"
        )
        return 0
    if not labels.is_file():
        raise EvaluationError(
            f"no labelling sheet at {labels}; run 'answerlab calibrate --export 30'"
        )
    payload = json.loads(labels.read_text(encoding="utf-8"))
    print(json.dumps(score_labels(payload["rows"]), indent=2))
    return 0


def _cmd_closed_book(args: argparse.Namespace, settings: Settings) -> int:
    dataset = load_eval_dataset(dataset_path(args, settings))
    llm = LLMClient(settings.llm)
    try:
        result = run_closed_book(dataset, llm)
    finally:
        llm.close()
    out = settings.paths.reports_dir / "closed_book.json"
    write_json(out, result)
    share = result["likely_known_share"]
    print(
        f"{result['likely_known_without_retrieval']} of {result['answerable_cases']} answerable "
        f"questions ({'n/a' if share is None else f'{share:.0%}'}) were likely answered correctly "
        f"with no retrieval by {result['model']}; details in {out}"
    )
    return 0


def _cmd_draft_dataset(args: argparse.Namespace, settings: Settings) -> int:
    spec = resolve_chunk_spec_name(args.spec, settings)
    llm = LLMClient(settings.llm)
    try:
        payload = draft_cases(settings.paths, llm, spec, args.per_doc, args.unanswerable, args.seed)
    finally:
        llm.close()
    dropped = payload.pop("_dropped")
    out = args.out or settings.paths.eval_dir / "dataset.draft.json"
    write_json(out, payload)
    print(f"wrote {len(payload['cases'])} draft cases to {out}")
    print(f"dropped drafts: {json.dumps(dropped)}")
    print("review every case, remove the DRAFT: marker, then save as data/eval/dataset.json")
    return 0
