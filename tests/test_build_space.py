"""scripts/build_space.py ships only what the demo needs, and no secrets."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_space", ROOT / "scripts" / "build_space.py")
assert spec and spec.loader
build_space = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_space)


def make_root(tmp_path: Path, with_index: bool = True) -> Path:
    root = tmp_path / "proj"
    for relative, text in {
        "deploy/space/Dockerfile": "FROM python",
        "deploy/space/README.md": "---\nsdk: docker\n---",
        "app.py": "print()",
        "pyproject.toml": "[project]",
        "src/answerlab/__init__.py": "",
        "src/answerlab/__pycache__/x.pyc": "junk",
        ".env": "ANSWERLAB_LLM_API_KEY=secret",
        "data/documents/big.pdf": "pdf",
        "results/RESULTS.md": "# Results",
        "artifacts/index/small-500/chroma.sqlite3": "db",
        "artifacts/index/large-1200/chroma.sqlite3": "db",
    }.items():
        if not with_index and relative.startswith("artifacts"):
            continue
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_only_runtime_files_and_the_chosen_index_are_shipped(tmp_path: Path) -> None:
    root, out = make_root(tmp_path), tmp_path / "space"
    build_space.build(root, "small-500", out)

    shipped = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
    assert "Dockerfile" in shipped and "README.md" in shipped and "app.py" in shipped
    assert "artifacts/index/small-500/chroma.sqlite3" in shipped
    assert "results/RESULTS.md" in shipped and ".gitattributes" in shipped
    assert not any("large-1200" in p or "documents" in p or p == ".env" for p in shipped)
    assert not any("__pycache__" in p for p in shipped)
    assert "secret" not in "".join((out / p).read_text() for p in shipped if p != "app.py")


def test_a_missing_index_stops_the_build_with_the_command_to_fix_it(tmp_path: Path) -> None:
    root = make_root(tmp_path, with_index=False)
    with pytest.raises(SystemExit, match="answerlab index --spec small-500"):
        build_space.build(root, "small-500", tmp_path / "space")


def test_the_space_readme_declares_a_docker_sdk_on_the_port_the_app_uses() -> None:
    text = (ROOT / "deploy" / "space" / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in text and "app_port: 7860" in text
    assert "7860" in (ROOT / "deploy" / "space" / "Dockerfile").read_text(encoding="utf-8")
