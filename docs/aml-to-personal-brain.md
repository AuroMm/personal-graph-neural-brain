# AML → Personal Brain: primitive mapping

基于反洗钱图神经网络训练的 Agent Skill，李靖提出。反洗钱原语如何入模：

| AML primitive | Personal brain | Where |
|---|---|---|
| Entity graph (accounts/devices/merchants) | Doc/chunk/entity/tool/category/person nodes | pipeline graph build |
| Typed transaction relations | 10 typed relations, learned normalised gates | gnn.py gates |
| Risk propagation | Relevance propagation via 3-layer message passing + teleport | gnn.py forward |
| Motif detection (cycles, fan-in/out) | Node motif features: degree, relation diversity, triangle closure | pipeline motif_features |
| Flow attention | Query-conditioned relation attention | gnn.py fit_attention |
| Hard-example mining / focal loss | Focal link loss (gamma=1) | gnn.py loss |
| Case disposition feedback | learn() feedback fine-tunes the GNN directly | finetune_feedback |
| Alert triage (investigate/escalate/dismiss) | Recall / Clarify / Abstain three-state gate | PersonalBrain.decide |
| Suspicious-pattern radar | Brain Radar: contradictions, sourceless cycles, pollution trace | PersonalBrain.radar |
| Data-poisoning / mule accounts | Source-trust tiers + injection-risk down-weighting (heuristic, not a guarantee) | trust.py |
| Bi-temporal case timeline | valid_from/learned_at facts + as_of ranking | personal.py |
