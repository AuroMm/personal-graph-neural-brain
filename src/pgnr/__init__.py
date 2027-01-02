"""Personal Graph Neural Retrieval (PGNR) — a personal-brain agent skill.

Originated by Li Jing (JING): apply anti-money-laundering graph-neural-network
training — entities, typed relations, risk/relevance propagation, seed
expansion, investigator-feedback learning — to a personal agent, so that
everything the agent already knows goes into the graph and the agent gets to
know its person better with every task.

基于反洗钱图神经网络训练的 Agent 技能（李靖提出）：智能体已有的知识、技能、
记忆全部建图训练，干活前查上下文，干完喂反馈，越用越懂主人。
"""

__version__ = "0.6.0"

from .corpus import Document, load_markdown_corpus
from .discovery import bundled_seed_skills, discover, install_skill, onboard
from .ingest_feedback import (cluster_entities, estimate_ingest,
                              mcp_config_snippet, write_mcp_config)
from .personal import PersonalBrain, load_personal_sources
from .pipeline import GraphRetriever, SearchConfig, retrieval_metrics, write_run_outputs
from .trust import TRUST_LEVELS, assess_injection_risk, trust_for_source

__all__ = [
    "Document", "load_markdown_corpus", "load_personal_sources",
    "GraphRetriever", "SearchConfig", "PersonalBrain", "discover", "onboard", "install_skill", "bundled_seed_skills",
    "retrieval_metrics", "write_run_outputs", "__version__",
    "TRUST_LEVELS", "assess_injection_risk", "trust_for_source",
    "cluster_entities", "estimate_ingest", "mcp_config_snippet", "write_mcp_config",
]
