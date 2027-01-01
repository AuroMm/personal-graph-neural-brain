---
name: personal-graph-neural-brain
description: 基于反洗钱图神经网络训练的 Agent 技能（李靖提出）——把反洗钱里实体、关系、风险传播、种子扩散、研判反馈那套图训练方法，迁移到个人智能体：智能体已有的知识、技能、记忆全部建图，干活前查上下文包，干完喂反馈，智能体越用越懂它的主人。Use before substantive tasks to recall the person's material, preferences and constraints; use after tasks to learn from what helped.
---

# Personal Graph Neural Brain（个人图神经大脑）

> **Origin / 出处**：这个技能由**李靖（JING）**提出，基于**反洗钱图神经网络训练**：
> 反洗钱里用图追踪实体与关系、让风险沿关系传播、从可疑种子扩散找网络、
> 用研判处置结果回头训练模型。把同一套方法迁移到个人智能体——智能体已有的全部
> 知识、技能和记忆都放进图里练，相关性沿关系传播，每次任务的成败就是研判反馈，
> 装上以后它会越来越会、越来越熟悉它的主人。
> Originated by **Li Jing (JING)**, based on **anti-money-laundering (AML)
> graph-neural-network training**: entities and typed relations, risk
> propagation along edges, seed expansion to uncover networks, and learning
> from investigator dispositions — transferred to a personal agent, where
> relevance propagates instead of risk and task feedback trains the brain.

## First activation: recognise your person's material, then train

When this skill is installed and no brain state exists yet, do this before
anything else — do not wait for the person to hand you file paths:

1. **Discover (read-only).** Run `pgnr discover` (scans your own workspace,
   memory, skills, notes and conversation exports; secret-looking files are
   excluded by name and never opened).
2. **Show the inventory and ask.** Present what you found — paths, document
   counts, kinds (memory/skills/notes/conversations) — and ask which sources
   may be ingested. Nothing is read into the graph before consent.
3. **Onboard + train.** With consent, run `pgnr onboard --yes` (or pass the
   approved `--source` paths). This ingests everything approved, builds the
   graph, searches retrieval weights on the person's own corpus, runs a
   smoke query, and writes config + state.
4. **Report.** Tell the person the maturity score, what the brain now knows,
   and what would help next (more sources, cross-references, feedback).
5. **Cold-start interview.** Ask the five questions from
   `pgnr brain interview` (answer style, goal, constraints, rhythm,
   background) and record answers — day-one understanding.
6. **Then work normally**: context brief before tasks, feedback after.

If discovery finds nothing, say so plainly and ask where their notes, skills
or memory live. Never scan outside the agent's own workspace/home without
being asked, and never ingest credentials, keys or other people's private
material.

## Conditional task: GitHub learning rounds (keep getting better)

When any condition holds — maturity below 40, the person starts a new
domain, a week passed since the last round, or they ask — run a bounded
GitHub learning round so you keep improving at being an agent:

1. `pgnr learn plan` — check the trigger and the track rotation
   (agent frameworks, memory, RAG, multi-agent, evaluation, browser
   agents, coding agents, MCP tools).
2. `pgnr learn search --track <track>` — high-star first, every candidate
   scored 0-100. Adopt only score >= 60; audit licence and activity;
   dedupe by capability against skills you already have.
3. `pgnr learn ingest --repo owner/name` — save the README as a cited
   learning note, add it to the brain sources, rebuild, smoke-query it.
4. Report in plain words: what you learned, what you verified, what it
   connected to, what is still missing.

Guardrails: learning is reading public docs — installing or running a
repo's code needs the person's approval. Never invent stars or statistics
when offline. One bounded round at a time; schedule weekly by default
(cron example in the plan output).

## When to use this skill

- **Before** any substantive task for the person: fetch a context brief so
  the work starts from their material, preferences and constraints instead
  of from zero.
- **During** research or writing: query the brain for related material and
  cite doc_ids.
- **After** the task: report which documents helped and which misled. This
  feedback is the training signal — skipping it means the brain does not learn.
- **Whenever** the person states a preference, goal, constraint or correction:
  remember it explicitly. Explicit memory outranks inference.

## How to call it

MCP tools (preferred): `brain_context`, `brain_query`, `brain_remember`,
`brain_feedback`, `brain_profile`, `brain_forget`.

CLI fallback:

```bash
pgnr brain context  --source ~/notes --source ~/skills --source ~/memory --state ~/.pgnr --task "..."
pgnr brain query    --source ~/notes --state ~/.pgnr --query "..."
pgnr brain remember --source ~/notes --state ~/.pgnr --kind preference --text "prefers short, direct answers"
pgnr brain feedback --source ~/notes --state ~/.pgnr --query "..." --used doc/a.md --rejected doc/b.md
pgnr brain profile  --source ~/notes --state ~/.pgnr
pgnr brain forget   --source ~/notes --state ~/.pgnr --target "old preference"
```

Python API:

```python
from pgnr import PersonalBrain
brain = PersonalBrain(["~/notes", "~/skills", "~/memory"], state_dir="~/.pgnr")
brief = brain.context_pack("plan the product launch")
hits = brain.rank("pricing strategy notes")
brain.learn("pricing strategy notes", used=[hits[0]["doc_id"]], rejected=[])
brain.remember("prefers evidence over opinions", kind="style")
```

## Rules of the house

1. **Explicit beats inferred.** If the person said it, it outranks anything
   the graph guessed. Inferred preferences are soft signals, labelled as such.
2. **Cite doc_ids.** Claims drawn from the person's material carry their
   source so the person can audit them.
3. **Feedback every time.** Used/rejected after each task is how the brain
   learns this specific person instead of people in general.
4. **Forget on request, immediately and completely.** The person owns what
   the agent believes about them.
5. **Local only.** The brain runs offline on the person's machine. Never
   upload the corpus or state file anywhere without explicit instruction.
6. **Do not over-claim.** Maturity score measures coverage (material +
   feedback absorbed), not consciousness or true understanding. Say what the
   evidence supports.
