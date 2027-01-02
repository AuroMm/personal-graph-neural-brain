# Publishing (GitHub)

Repository: https://github.com/AuroMm/personal-graph-neural-brain
Current version: 0.7.0. Distribution is GitHub only — the package is not
published to PyPI; install from the git URL or the release zip.

## Before a release

- [ ] Privacy review (`docs/PRIVACY.md`): secrets scan, no private corpus,
      memory, notes or credentials in the tree.
- [ ] Full test suite passes; README numbers match measured reports
      (rerun after code/corpus changes; never hand-edit numbers).
- [ ] Version consistent: `pyproject.toml`, `pgnr.__version__`, README
      (CN/EN), `CITATION.cff`, `CHANGELOG.md`, `RELEASE_NOTES.md`.
- [ ] `SKILL.md` root copy and `src/pgnr/SKILL.md` packaged copy in sync.

## Release

1. Push text changes to `main`; binary assets (cover/metrics/diagrams)
   are uploaded through the GitHub web UI.
2. Create a new GitHub release `vX.Y.Z` targeting `main`: cover image
   first (`assets/cover.png`), then the Chinese introduction, then the
   English introduction; attach
   `personal-graph-neural-retrieval-vX.Y.Z.zip`.
3. Verify the release page renders and the README badges/numbers are
   current. A new release (not an edit of an old one) is what appears in
   the GitHub app activity feed.
4. Social preview and About description live in repo Settings; the
   README head image (`assets/banner.svg`) is separate from the cover.

## Versioning

Semantic versioning. Any change to the evaluation protocol or metric
definition is a major-version change, because it invalidates comparisons
with earlier reported numbers.
