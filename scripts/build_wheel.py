#!/usr/bin/env python3
"""Build the wheel into dist/ and verify what is inside it.

Usage:
    python scripts/build_wheel.py            # build + verify
    python scripts/build_wheel.py --check    # also install into a
                                             # throwaway venv and run
                                             # `pgnr --help` from it

The verification is the point: a wheel that builds but is missing
seed-skills or entry points installs "successfully" and fails later.
Checks: exactly one wheel produced, both console scripts declared,
seed-skills present, package modules present, size + sha256 printed.
Stdlib only; the build itself is `pip wheel . -w dist --no-deps`
(build isolation fetches setuptools>=68 per pyproject.toml).
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"


def build() -> Path:
    DIST.mkdir(exist_ok=True)
    for old in DIST.glob("personal_graph_neural_retrieval-*.whl"):
        old.unlink()
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", str(ROOT),
         "-w", str(DIST), "--no-deps"],
        check=True,
    )
    wheels = sorted(DIST.glob("personal_graph_neural_retrieval-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected exactly 1 wheel in dist/, got {wheels}")
    return wheels[0]


def verify(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        entry = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
        if not entry:
            raise SystemExit("wheel has no entry_points.txt")
        scripts = zf.read(entry[0]).decode()
        for cmd in ("pgnr =", "pgnr-mcp ="):
            if cmd not in scripts:
                raise SystemExit(f"console script missing from wheel: {cmd}")
        seeds = [n for n in names if "seed-skills/" in n and n.endswith(".md")]
        if len(seeds) < 20:
            raise SystemExit(f"seed-skills missing from wheel: {len(seeds)} files")
        modules = [n for n in names
                   if n.startswith("pgnr/") and n.endswith(".py")]
        if len(modules) < 20:
            raise SystemExit(f"package modules missing from wheel: {modules}")
        meta = [n for n in names if n.endswith(".dist-info/METADATA")][0]
        requires = [line for line in zf.read(meta).decode().splitlines()
                    if line.startswith("Requires-Dist:")]
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    print(f"wheel: {wheel.name}  {wheel.stat().st_size:,} bytes")
    print(f"sha256: {digest}")
    print(f"contents: {len(names)} files, {len(modules)} modules, "
          f"{len(seeds)} seed-skills")
    print("requires: " + "; ".join(r.removeprefix("Requires-Dist: ")
                                    for r in requires))


def check_install(wheel: Path) -> None:
    """Install into a throwaway venv (with deps) and run the CLI."""
    with tempfile.TemporaryDirectory(prefix="pgnr-wheel-check-") as tmp:
        venv = Path(tmp) / "venv"
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
        bin_dir = venv / ("Scripts" if sys.platform == "win32" else "bin")
        subprocess.run([str(bin_dir / "pip"), "install", "-q", str(wheel)],
                       check=True)
        out = subprocess.run([str(bin_dir / "pgnr"), "--help"],
                             check=True, capture_output=True, text=True,
                             cwd=tmp)  # not the repo: prove the wheel stands alone
        first = out.stdout.splitlines()[0] if out.stdout else ""
        print(f"clean-venv install OK; `pgnr --help` -> {first}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="also install into a throwaway venv and "
                             "run `pgnr --help`")
    args = parser.parse_args()
    wheel = build()
    verify(wheel)
    if args.check:
        check_install(wheel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
