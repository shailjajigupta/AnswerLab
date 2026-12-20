#!/usr/bin/env python3
"""Assemble a minimal, deployable Hugging Face Space folder in dist/space/.

    python scripts/build_space.py --spec small-500

Copies only what the demo needs at run time: the package, app.py, the vector index of one
chunking configuration, and the results table. Documents, chunks and tests stay behind.
The Space's secrets (API keys) are never copied; set them in the Space settings.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LFS_RULES = (
    "artifacts/index/** filter=lfs diff=lfs merge=lfs -text\n"
    "*.sqlite3 filter=lfs diff=lfs merge=lfs -text\n"
    "*.bin filter=lfs diff=lfs merge=lfs -text\n"
)
IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info")


def build(root: Path, spec: str, out: Path) -> list[str]:
    index = root / "artifacts" / "index" / spec
    if not index.is_dir():
        raise SystemExit(f"no index for {spec!r} at {index}; run 'answerlab index --spec {spec}'")
    results = root / "results" / "RESULTS.md"
    if not results.is_file():
        print(
            "warning: results/RESULTS.md is missing; the Evaluation tab will be empty",
            file=sys.stderr,
        )

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    copied: list[str] = []

    def put(source: Path, relative: str) -> None:
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=IGNORED)
        else:
            shutil.copy2(source, target)
        copied.append(relative)

    put(root / "deploy" / "space" / "Dockerfile", "Dockerfile")
    put(root / "deploy" / "space" / "README.md", "README.md")
    put(root / "app.py", "app.py")
    put(root / "pyproject.toml", "pyproject.toml")
    put(root / "src", "src")
    put(index, f"artifacts/index/{spec}")
    if results.is_file():
        put(root / "results", "results")
    else:
        (out / "results").mkdir()
        (out / "results" / ".keep").write_text("", encoding="utf-8")
    (out / ".gitattributes").write_text(LFS_RULES, encoding="utf-8")
    return copied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--spec", required=True, help="chunking configuration to ship, e.g. small-500"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=None, help="default: <root>/dist/space")
    args = parser.parse_args(argv)
    out = args.out or args.root / "dist" / "space"
    copied = build(args.root, args.spec, out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"built {out} ({size:.1f} MB): {', '.join(copied)}")
    print("next: see docs/DEPLOY.md, step 'Push the folder to your Space'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
