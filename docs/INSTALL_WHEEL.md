# Installing from a wheel / one-line trial with uvx

Measured 2027-01-02 (Python 3.12, linux x86_64, pip 24,
uv 0.14.0). There is no PyPI release — the maintainer cancelled it —
so every route below installs from this repository or from a wheel
built from it. Dependencies (numpy/scipy/scikit-learn, ~60 MB of
wheels) come from PyPI in all routes; the package itself is ~0.2 MB.

## Build and verify a wheel

```bash
python scripts/build_wheel.py           # pip wheel . -w dist --no-deps, then verify contents
python scripts/build_wheel.py --check   # + install into a throwaway venv, run `pgnr --help`
```

Measured output for 0.7.0: `personal_graph_neural_retrieval-0.7.0-py3-none-any.whl`,
197,647 bytes, 52 files (23 modules, 22 seed-skills), console scripts
`pgnr` and `pgnr-mcp` declared. The verify step fails the build if
seed-skills or entry points are missing — a wheel can build cleanly
and still be broken that way.

Install the built wheel anywhere:

```bash
pip install dist/personal_graph_neural_retrieval-0.7.0-py3-none-any.whl
pgnr --help
```

Verified in a clean venv with no repo on the path: install resolves
numpy 2.6.0 / scipy 1.18.1 / scikit-learn 1.10.0, `pgnr --help`
lists all subcommands, and the 22 seed-skills are readable from the
installed package.

## One-line trial with uvx

Requires [uv](https://docs.astral.sh/uv/). Because there is no PyPI
release, `uvx pgnr` alone cannot work — `--from` must point at the
source. All three forms below were run:

```bash
# from a local checkout (verified: builds + runs, ~18 s cold incl. deps)
uvx --from /path/to/personal-graph-neural-retrieval pgnr --help

# from a built wheel (verified: installs 8 packages, runs)
uvx --from dist/personal_graph_neural_retrieval-0.7.0-py3-none-any.whl pgnr --help

# from GitHub, no checkout (standard uvx form; NOT run by the
# maintainers yet — it fetches whatever is on the remote default
# branch, which may differ from a local tree)
uvx --from git+https://github.com/AuroMm/personal-graph-neural-brain.git pgnr discover --deep
```

Notes:

- First run downloads the dependency wheels (~60 MB, mostly scipy);
  uv caches them, later runs start in about a second.
- `uvx` runs in an ephemeral environment: fine for `discover` and
  trials, but for a persistent brain install properly
  (`pip install .` from a checkout, or the wheel above) so the
  `pgnr` / `pgnr-mcp` commands stay on PATH for agent MCP configs.
- If `uv` is not installed: `pip install uv` (38 MB binary) or the
  official installer from the uv docs. Plain `pip install .` needs
  nothing extra.
