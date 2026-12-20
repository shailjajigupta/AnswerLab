"""The results table: one row per saved run, written as markdown and CSV."""

from __future__ import annotations

import csv
import io
import shutil
from typing import Any

from ..paths import ProjectPaths
from .metrics import GenerationMetrics, OperationalMetrics, RetrievalMetrics
from .runner import list_run_files, read_run_file

__all__ = ["COLUMNS", "collect_rows", "render_markdown", "render_csv", "write_report"]

COLUMNS = (
    ("chunking", "spec"),
    ("K", "top_k"),
    ("Hit@K", "hit"),
    ("MRR@K", "mrr"),
    ("Cited expected", "citation_recall"),
    ("Faithfulness (judge)", "judge_faithfulness"),
    ("Faithfulness (citation coverage)", "citation_coverage"),
    ("Hallucinated answers", "hallucinated"),
    ("Abstained on unanswerable", "abstain_unanswerable"),
    ("Answered answerable", "answered_answerable"),
    ("Token F1", "token_f1"),
    ("Latency s", "latency"),
)


def collect_rows(paths: ProjectPaths) -> list[dict[str, Any]]:
    """One metrics row per saved run, in a stable order."""
    rows: list[dict[str, Any]] = []
    for run_file in list_run_files(paths):
        summary, records = read_run_file(run_file)
        k = summary.config.top_k
        retrieval = RetrievalMetrics(records, ks=(k,))
        generation = GenerationMetrics(records)
        operational = OperationalMetrics(records)
        rows.append(
            {
                "run_id": summary.run_id,
                "embedding": summary.config.embedding_model,
                "llm": summary.config.llm_model,
                "judge": summary.config.judge_model,
                "dataset": summary.config.dataset_version,
                "cases": summary.total_cases,
                "errors": summary.errors,
                "spec": summary.config.spec,
                "top_k": k,
                "hit": retrieval.recall[k],
                "mrr": retrieval.mrr[k],
                "citation_recall": generation.citation_recall,
                "judge_faithfulness": generation.judge_faithfulness_mean,
                "citation_coverage": generation.faithfulness_mean,
                "hallucinated": generation.hallucinated_answer_rate,
                "abstain_unanswerable": generation.abstention_rate_unanswerable,
                "answered_answerable": generation.answered_answerable_rate,
                "token_f1": generation.token_f1_mean,
                "latency": operational.mean_retrieval_seconds + operational.mean_generation_seconds,
            }
        )
    rows.sort(
        key=lambda r: (r["embedding"], r["llm"], r["dataset"], r["spec"], r["top_k"], r["run_id"])
    )
    return rows


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def render_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No saved runs yet. Run `answerlab experiment --judge` first._\n"
    out: list[str] = []
    groups: dict[tuple[str, str, str, str | None], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["embedding"], row["llm"], row["judge"]), []).append(
            row
        )
    for (dataset, embedding, llm, judge), group in groups.items():
        out.append(
            f"**Dataset** v{dataset} ({group[0]['cases']} cases) · **embedding** `{embedding}` · "
            f"**answerer** `{llm}` · **judge** `{judge or 'not run'}`"
        )
        out.append("")
        out.append("| " + " | ".join(label for label, _ in COLUMNS) + " |")
        out.append(
            "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(COLUMNS))) + " |"
        )
        for row in group:
            out.append("| " + " | ".join(_cell(row[key]) for _, key in COLUMNS) + " |")
        out.append("")
    out.append(
        "_Hit@K: share of answerable questions whose source passage was retrieved in the top K. "
        "Faithfulness (judge): share of answer claims the cited passages support, per an LLM judge "
        "(see the calibration numbers). Faithfulness (citation coverage): share of sentences "
        "carrying a valid citation, a structural proxy that cannot see hallucinated claims._"
    )
    return "\n".join(out) + "\n"


def render_csv(rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([label for label, _ in COLUMNS] + ["run_id", "embedding", "llm", "judge"])
    for row in rows:
        writer.writerow(
            [_cell(row[key]) for _, key in COLUMNS]
            + [row["run_id"], row["embedding"], row["llm"], row["judge"] or ""]
        )
    return buffer.getvalue()


def write_report(paths: ProjectPaths, out_dir_name: str = "results") -> tuple[str, list[str]]:
    """Write results/RESULTS.md, results/results.csv and a copy of every run file."""
    rows = collect_rows(paths)
    markdown = render_markdown(rows)
    out_dir = paths.root / out_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path, csv_path = out_dir / "RESULTS.md", out_dir / "results.csv"
    md_path.write_text("# Results\n\n" + markdown, encoding="utf-8")
    csv_path.write_text(render_csv(rows), encoding="utf-8")
    # Keep the raw runs next to the table: every number can be audited from the repo.
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
    for run_file in list_run_files(paths):
        shutil.copy2(run_file, runs_dir / run_file.name)
    return markdown, [str(md_path), str(csv_path), str(runs_dir)]
