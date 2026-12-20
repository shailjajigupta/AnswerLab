"""scripts/fetch_corpus.py against a local server: download, lock, verify, reject."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "fetch_corpus.py"
spec = importlib.util.spec_from_file_location("fetch_corpus", SCRIPT)
assert spec and spec.loader
fetch_corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_corpus)

PDF = b"%PDF-1.4\n% fake but starts like a pdf\n"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        bodies = {"/good.pdf": PDF, "/html.pdf": b"<html>not a pdf</html>"}
        body = bodies.get(self.path)
        self.send_response(200 if body is not None else 404)
        self.send_header("Content-Length", str(len(body or b"")))
        self.end_headers()
        self.wfile.write(body or b"")

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def write_manifest(tmp_path: Path, base: str, names: list[str]) -> Path:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"documents": [{"file_name": n, "url": f"{base}/{n}", "sha256": None} for n in names]}
        ),
        encoding="utf-8",
    )
    return manifest


def run(tmp_path: Path, manifest: Path, *flags: str) -> int:
    dest = tmp_path / "documents"
    return fetch_corpus.main(["--manifest", str(manifest), "--dest", str(dest), *flags])


def test_download_then_lock_then_detect_a_changed_file(tmp_path: Path, server: str) -> None:
    manifest = write_manifest(tmp_path, server, ["good.pdf"])
    assert run(tmp_path, manifest) == 0
    assert (tmp_path / "documents" / "good.pdf").read_bytes() == PDF

    assert run(tmp_path, manifest, "--lock") == 0
    pinned = json.loads(manifest.read_text())["documents"][0]["sha256"]
    assert pinned == fetch_corpus.sha256_of(tmp_path / "documents" / "good.pdf")
    assert run(tmp_path, manifest) == 0

    (tmp_path / "documents" / "good.pdf").write_bytes(PDF + b"tampered")
    assert run(tmp_path, manifest) == 1


def test_a_missing_url_and_a_non_pdf_are_failures_and_leave_no_file(
    tmp_path: Path, server: str, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = write_manifest(tmp_path, server, ["missing.pdf", "html.pdf", "good.pdf"])
    assert run(tmp_path, manifest) == 1
    out = capsys.readouterr().out
    assert "FAIL missing.pdf" in out and "not a PDF" in out
    assert sorted(p.name for p in (tmp_path / "documents").iterdir()) == ["good.pdf"]


def test_check_mode_downloads_nothing(tmp_path: Path, server: str) -> None:
    manifest = write_manifest(tmp_path, server, ["good.pdf", "missing.pdf"])
    assert run(tmp_path, manifest, "--check") == 1
    assert list((tmp_path / "documents").iterdir()) == []


def test_the_shipped_manifest_lists_at_least_twenty_unique_documents() -> None:
    documents = json.loads((SCRIPT.parent.parent / "corpus" / "manifest.json").read_text())[
        "documents"
    ]
    assert len(documents) >= 20
    assert len({d["file_name"] for d in documents}) == len(documents)
    assert all(d["url"].startswith("https://") for d in documents)
