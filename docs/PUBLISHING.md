# Publishing checklist (GitHub + Kaggle)

## Before anything goes public

- [ ] Replace the copyright holder in `LICENSE` and add author metadata in
      `pyproject.toml` / `CITATION.cff`.
- [ ] Run the privacy review in `docs/PRIVACY.md` (secrets scan, third-party
      rights, other people's data, clean directory — no private git history).
- [ ] `pip install -e .[dev] && pytest` passes.
- [ ] Demo run completes and `REPORT.md` numbers match the README table
      (rerun after any code or corpus change; do not hand-edit numbers).

## GitHub

```bash
git init
git add .
git commit -m "Personal Graph Neural Retrieval v0.1.0"
git branch -M main
git remote add origin https://github.com/<you>/personal-graph-neural-retrieval.git
git push -u origin main
```

Suggested repository settings: description from `pyproject.toml`, topics
`graph-neural-network`, `retrieval`, `knowledge-base`, `pagerank`, `rag`;
enable Issues; add the demo report screenshot or table to the release notes.
Tag the release: `git tag v0.1.0 && git push --tags`.

## Kaggle

Two artefacts work well:

1. **Notebook** — upload `notebooks/kaggle_demo.ipynb`. It installs nothing
   beyond Kaggle's preinstalled NumPy/SciPy/scikit-learn, builds a small
   synthetic corpus inline, trains, and queries. Set the notebook to public
   only after it runs end to end on Kaggle's environment.
2. **Dataset** — zip `examples/corpus` plus `REPORT.md` from a demo run if
   you want a downloadable companion. Do not upload a private corpus.

Kaggle notebooks run offline by default in competitions but with internet
available in normal notebooks; this demo needs no internet either way.

## Versioning

Semantic versioning. Any change to the evaluation protocol or metric
definition is a major-version change, because it invalidates comparisons
with earlier reported numbers.
