# The personal brain: learning loop, profile, forgetting, governance

## What "getting to know the person" means here, mechanically

Four kinds of knowledge, kept separate because they deserve different trust:

1. **Corpus knowledge** — everything ingested, searchable by graph
   propagation. Evidence: the documents themselves, cited by doc_id.
2. **Explicit memory** — facts, preferences, goals, style, constraints the
   person stated. Stored with provenance, confidence and evidence count.
   Always outranks inference.
3. **Inferred affinities** — document/category/entity preferences learned
   from used/rejected feedback. Always labelled inferred, with the feedback
   count behind them. Decay over time so old interests fade.
4. **Learned retrieval weights** — feature-weight deltas from feedback
   (perceptron-style) on top of the corpus-searched configuration.

## The loop

```
before task:  context_pack(task)  -> explicit memory + inferred signals
                                     + cited relevant material + reasons
after task:   learn(query, used, rejected, outcome)
              -> affinity updates (doc/category/entity, decayed, capped)
              -> feature-weight deltas (used vs rejected contrast)
any time:     remember(...) explicit facts; forget(...) on request
```

Feedback is the training signal, the same role investigator dispositions
play in AML model training: the system proposes, the human disposes, the
model updates. An agent that never sends feedback gets a static brain; the
skill instructions make feedback part of finishing a task.

## Profile and maturity

`profile()` returns explicit memory grouped by kind, inferred preferences,
top concepts, recent topics, interaction count and a maturity score
(0–100: corpus breadth, cross-references, feedback, explicit memory) with
concrete next steps. Maturity measures coverage absorbed, not understanding
or consciousness, and the output says so.

## Governance (learned from production agent memory)

- `audit()` — duplicate facts, possible conflicts (same kind, overlapping
  topic, different wording), low-confidence facts, very strong affinities.
  Reports; never deletes silently. Conflicts are resolved with the person.
- `forget(target)` — remove facts by id/substring and reset matching
  affinities immediately.
- `export_backup()` — dated JSON export of learned state, stored outside
  the state directory so backups are not re-ingested as duplicate memory.
- `health_check()` / `pgnr brain doctor` — self-check gate: sources exist,
  graph built, state writable, smoke query answers, no secret-looking files
  ingested.

## Humanisation, honestly

The brain feels more human when three things hold: it starts from the
person's own material instead of generic knowledge, it remembers what they
said and shows its sources, and it visibly improves from correction. It is
not a person and does not claim to be. Warmth belongs in the agent's voice;
the brain's job is evidence, memory and learning.
