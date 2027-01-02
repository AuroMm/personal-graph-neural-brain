# Privacy and publication safety

This project was extracted from a private personal knowledge base. The
extraction rule was simple: **publish the method and the code, never the
corpus.**

## What is not in this repository

- No private notes, memory files, personal documents or skill texts.
- No credentials, tokens, account identifiers or personal data.
- The example corpus is synthetic, written for this project, and contains no
  real person's information.
- No trained model from the private corpus. `model.json` files produced by
  your own runs contain configuration, weights and aggregate metrics only —
  but graph statistics (document counts per category, link counts) can still
  describe a private corpus, so review before sharing them.

## Before publishing your own corpus or results

1. Inventory what would be published: documents, titles, file names, folder
   names, graph statistics, history logs. File names and titles leak content
   even when bodies are removed.
2. Search for secrets with a dedicated scanner (e.g. gitleaks) *and* by eye.
   The loader's built-in redaction (API keys, passwords, private keys,
   emails) is defence in depth for indexing, not a publication review.
3. Check third-party rights: notes quoting books, articles, course material
   or other people's messages are not yours to license.
4. Check other people: messages, names, photos and personal details about
   anyone else need their consent, not just yours.
5. Publish from a clean directory, not by flipping a private repo public —
   git history remembers everything that was ever committed.
6. Decide the license deliberately; MIT here covers the code, not any corpus
   you add later.

## Runtime privacy

PGNR runs fully offline: no network calls, no telemetry, no API keys.
Embeddings are computed locally with TF-IDF/SVD. If you swap in a hosted
embedding or reranking API, your corpus text leaves the machine — that is a
different privacy posture and should be documented as such.


## Poisoning defence boundary (heuristic)

Source-trust tiers and injection-pattern detection are heuristics:
pattern lists and provenance labels, not a security guarantee. A
determined poisoned document written in plain language with owner-file
provenance will not be caught. The defence raises the cost of casual
injection and makes low-trust material visible/auditable (Brain Radar);
it does not prove material is clean.
