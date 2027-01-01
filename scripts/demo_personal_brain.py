#!/usr/bin/env python3
"""Day 1 vs. after feedback: watch the brain get to know its person.

Synthetic persona ("Alex") only — no real person's data.
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pgnr import PersonalBrain

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "artifacts" / "persona-brain"


def show(brain: PersonalBrain, query: str, label: str) -> list[dict]:
    hits = brain.rank(query, top_k=5)
    print(f"\n{label}: {query!r}")
    for i, hit in enumerate(hits, 1):
        print(f"  {i}. {hit['title']}  score={hit['score']} boost={hit['personal_boost']}")
        print(f"     why: {'; '.join(hit['why'])}")
    return hits


def main() -> int:
    if STATE.exists():
        shutil.rmtree(STATE)
    brain = PersonalBrain([ROOT / "examples" / "persona"], STATE)
    profile = brain.profile()
    print(f"Day 1 maturity: {profile['maturity']['score']}/100 "
          f"({profile['maturity']['stage']})")
    print("Next steps:", "; ".join(profile["maturity"]["next_steps"]))

    query = "what should we charge retailers and how do we keep them"
    show(brain, query, "Day 1 ranking")

    # The person tells the brain a few things explicitly.
    brain.remember("prefers short, direct answers with evidence first", kind="style")
    brain.remember("simple pricing a shop owner can explain in one sentence", kind="preference")
    brain.remember("no paid ads until retention is proven", kind="constraint")
    brain.remember("launch the analytics product for independent retailers", kind="goal")

    # Several tasks' worth of feedback: pricing/retention material helped,
    # unrelated learning/travel material did not.
    for _ in range(6):
        brain.learn(query,
                    used=["persona/projects/pricing-strategy.md",
                          "persona/projects/unit-economics.md",
                          "persona/projects/customer-interviews.md"],
                    rejected=["persona/learning/spanish-practice.md",
                              "persona/preferences/travel-plans.md"],
                    outcome="helped pricing decision")
    show(brain, query, "After feedback ranking")

    profile = brain.profile()
    print(f"\nMaturity now: {profile['maturity']['score']}/100 "
          f"({profile['maturity']['stage']}), "
          f"{profile['interactions_learned_from']} interactions learned from")
    print("Inferred preferences:", profile["inferred_preferences"])
    print("\n--- Context brief the agent reads before the next task ---\n")
    print(brain.context_pack("prepare the pricing decision for Friday", top_k=4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
