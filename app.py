"""The demo page: ask the corpus a question, see the answer, its citations and its sources.

Run locally:  python app.py          (needs an index and the API keys in .env)
Hosted:       see docs/DEPLOY.md     (Hugging Face Spaces, Docker)
"""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # a public demo should not phone home

from answerlab.config import load_settings
from answerlab.web import DemoService, RateLimiter, load_results_markdown

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover - only hit without the demo extra
    raise SystemExit("the demo needs Gradio: pip install -e '.[demo]'") from exc

INTRO = """\
# AnswerLab: grounded Q&A with a measured failure rate

Ask a question about the document collection. Every claim in the answer cites a numbered
passage, and the table underneath shows exactly what was retrieved. When the documents do
not contain the answer, the system says so instead of guessing.

The **Evaluation** tab shows how often this system is right and where it fails.
"""

EXAMPLES = [
    "What are the core functions of the NIST Cybersecurity Framework 2.0?",
    "What are the four functions of the NIST AI Risk Management Framework?",
    "What are the essential characteristics of cloud computing?",
    "Who won the 2022 football world cup?",
]


def build_demo(service: DemoService) -> gr.Blocks:
    def ask(question: str, request: gr.Request):
        forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        visitor = forwarded or (request.client.host if request.client else "unknown")
        result = service.ask(question, visitor)
        return result.answer, result.status, result.sources

    with gr.Blocks(title="AnswerLab") as demo:
        gr.Markdown(INTRO)
        with gr.Tab("Ask"):
            question = gr.Textbox(
                label="Question", lines=2, max_lines=4, placeholder="Ask about the documents..."
            )
            button = gr.Button("Ask", variant="primary")
            answer = gr.Markdown(label="Answer")
            status = gr.Markdown()
            sources = gr.Dataframe(
                headers=["#", "Document", "Pages", "Sim.", "Passage"],
                column_widths=["11%", "22%", "7%", "7%", "53%"],
                datatype=["str", "str", "str", "number", "str"],
                label="Retrieved passages (✓ = cited in the answer)",
                wrap=True,
                interactive=False,
            )
            gr.Examples(EXAMPLES, inputs=question)
            outputs = [answer, status, sources]
            button.click(ask, question, outputs)
            question.submit(ask, question, outputs)
        with gr.Tab("Evaluation"):
            gr.Markdown(load_results_markdown(service.settings.root))
    return demo


def main() -> None:
    settings = load_settings()
    service = DemoService(
        settings,
        spec=os.environ.get("DEMO_SPEC") or None,
        top_k=int(os.environ.get("DEMO_TOP_K", "5")),
        limiter=RateLimiter(
            per_visitor=int(os.environ.get("DEMO_PER_VISITOR_HOURLY", "10")),
            global_cap=int(os.environ.get("DEMO_DAILY_CAP", "200")),
        ),
    )
    build_demo(service).queue(max_size=16).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        # DEMO_SHARE=1 prints a temporary public https://....gradio.live link (about 72 hours)
        share=os.environ.get("DEMO_SHARE") == "1",
    )


if __name__ == "__main__":
    main()
