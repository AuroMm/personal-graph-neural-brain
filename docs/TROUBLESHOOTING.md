# Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `discover` finds nothing | Material lives outside cwd/home layouts | `pgnr discover --root /path/to/workspace`, or pass `--source` to onboard |
| Onboard uses default weights | Fewer than 10 cross-references | Reference notes by file name; feedback learning still works; retrain later |
| Rankings ignore new notes | Sources changed since onboarding | `pgnr brain changes`, then re-run onboard/train |
| Brain keeps surfacing old interests | Affinities decay slowly by design | Send rejected feedback; `forget` the topic; check `audit` strong affinities |
| Duplicate notes dominate | Same note in several folders | Built-in dedupe report in profile; remove source duplicates |
| Context brief too long | Token budget | `--token-budget 900`, lower `--top-k` |
| Chinese queries rank poorly | Sparse cross-references / entities | Add keyword lines to notes; deep discovery shows language mix; feedback helps fastest |
| `ModuleNotFoundError: sklearn` | Dependencies not installed | `pip install -e .` in the environment the agent actually runs |
| MCP tool errors | `PGNR_SOURCES` unset or wrong separator | Colon-separated paths on POSIX (`os.pathsep`); check `integrations/mcp.json` |
| Want a clean slate | — | Delete the state directory; corpus untouched; re-onboard |

## Diagnostics order

1. `pgnr brain doctor` — sources, graph, state, smoke query, secret check.
2. `pgnr brain profile` — maturity, explicit vs inferred, open loops.
3. `pgnr brain audit` — conflicts and stale beliefs.
4. `pgnr brain changes` — source drift.
