"""Install/CI surface checks (line C): wheel, entry points, CI matrix.

The wheel build itself is gated behind PGNR_WHEEL_TEST=1 because it
spawns pip with build isolation (network + ~seconds); CI's wheel job
runs scripts/build_wheel.py --check unconditionally, and the gated
test here is for local/release verification:

    PGNR_WHEEL_TEST=1 pytest tests/test_install20.py -q
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_console_scripts_declared() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'pgnr = "pgnr.cli:main"' in pyproject
    assert 'pgnr-mcp = "pgnr.mcp_server:main"' in pyproject


def test_console_script_targets_importable() -> None:
    from pgnr.cli import main as cli_main
    from pgnr.mcp_server import main as mcp_main

    assert callable(cli_main)
    assert callable(mcp_main)


def test_seed_skills_shipped_in_package_data() -> None:
    seeds = list((ROOT / "src" / "pgnr" / "seed-skills").rglob("*.md"))
    assert len(seeds) >= 20
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "seed-skills/**/*.md" in pyproject


def test_ci_matrix_covers_platforms_and_python313() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8")
    for needle in ("ubuntu-latest", "windows-latest", "macos-latest",
                   '"3.10"', '"3.11"', '"3.12"', '"3.13"',
                   "ruff check", "mypy", "build_wheel.py"):
        assert needle in ci, f"CI missing {needle}"


def test_install_docs_present() -> None:
    assert (ROOT / "docs" / "INSTALL_WHEEL.md").is_file()
    assert (ROOT / "docs" / "SKLEARN_EVAL.md").is_file()
    assert (ROOT / "scripts" / "build_wheel.py").is_file()


@pytest.mark.skipif(os.environ.get("PGNR_WHEEL_TEST") != "1",
                    reason="set PGNR_WHEEL_TEST=1 to build a real wheel")
def test_wheel_builds_with_entry_points_and_seed_skills(
        tmp_path: Path) -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", str(ROOT),
         "-w", str(tmp_path), "--no-deps", "-q"],
        check=True,
    )
    wheels = list(tmp_path.glob("personal_graph_neural_retrieval-*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()
        entry = [n for n in names
                 if n.endswith(".dist-info/entry_points.txt")]
        assert entry, "wheel has no entry_points.txt"
        scripts = zf.read(entry[0]).decode()
        assert "pgnr =" in scripts
        assert "pgnr-mcp =" in scripts
        seeds = [n for n in names
                 if "seed-skills/" in n and n.endswith(".md")]
        assert len(seeds) >= 20
