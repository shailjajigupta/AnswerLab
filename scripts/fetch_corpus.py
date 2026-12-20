#!/usr/bin/env python3
"""Download, verify and pin the evaluation corpus listed in corpus/manifest.json.

    python scripts/fetch_corpus.py            download missing documents, verify known hashes
    python scripts/fetch_corpus.py --check    only test that every URL answers with a PDF
    python scripts/fetch_corpus.py --lock     record the SHA-256 of every downloaded file

Standard library only. Files land in data/documents/. A hash mismatch is an error: the
evaluation dataset quotes passages from specific versions of these files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "answerlab-corpus-fetcher/0.1 (+research use)"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def open_url(url: str, timeout: float):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310 - https URLs from the manifest


def check(entry: dict, timeout: float) -> str | None:
    """None when the URL serves a PDF, otherwise the reason it does not."""
    try:
        with open_url(entry["url"], timeout) as response:
            head = response.read(5)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return str(exc)
    return None if head.startswith(b"%PDF") else "response is not a PDF"


def download(entry: dict, target: Path, timeout: float) -> str | None:
    """Fetch one file atomically. Returns an error message or None."""
    partial = target.with_suffix(target.suffix + ".part")
    try:
        with open_url(entry["url"], timeout) as response, partial.open("wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        partial.unlink(missing_ok=True)
        return str(exc)
    if not partial.read_bytes()[:5].startswith(b"%PDF"):
        partial.unlink(missing_ok=True)
        return "response is not a PDF"
    partial.replace(target)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--manifest", type=Path, default=ROOT / "corpus" / "manifest.json")
    parser.add_argument("--dest", type=Path, default=ROOT / "data" / "documents")
    parser.add_argument("--timeout", type=float, default=60.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="test every URL, download nothing")
    mode.add_argument("--lock", action="store_true", help="write the SHA-256 of each file back")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest["documents"]
    args.dest.mkdir(parents=True, exist_ok=True)
    failures = 0

    for entry in entries:
        name, target = entry["file_name"], args.dest / entry["file_name"]
        if args.check:
            problem = check(entry, args.timeout)
            print(
                f"{'ok  ' if problem is None else 'FAIL'} {name}"
                + (f"  ({problem})" if problem else "")
            )
            failures += problem is not None
            continue
        if not target.is_file():
            problem = download(entry, target, args.timeout)
            if problem:
                print(f"FAIL {name}  ({problem})")
                failures += 1
                continue
            print(f"got  {name}")
        pinned = entry.get("sha256")
        actual = sha256_of(target)
        if args.lock:
            entry["sha256"] = actual
        elif pinned and pinned != actual:
            print(f"HASH MISMATCH {name}: manifest {pinned[:12]}..., file {actual[:12]}...")
            failures += 1

    if args.lock:
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"pinned {sum(1 for e in entries if e.get('sha256'))} hashes in {args.manifest}")
    print(f"{len(entries) - failures} of {len(entries)} documents ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
