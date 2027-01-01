# Contributing

- Keep the evaluation protocol honest: held-out fact edges, validation-only
  selection, baselines printed beside every result. A change that improves a
  number by leaking the test split will not be merged.
- New features need a test on the bundled corpus and a note in
  `docs/ARCHITECTURE.md` explaining the mechanism, not just the gain.
- No private corpora, credentials or personal data in issues, tests or
  fixtures. Synthetic examples only.
- Run `pytest -q` and `python scripts/run_demo.py` before opening a PR.
  If demo numbers change, update the README table from the generated
  `REPORT.md`, never by hand.
