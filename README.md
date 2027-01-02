# Personal Graph Neural Brain（个人图神经大脑）

![Personal Graph Neural Brain](assets/banner.svg)

![60-second demo](assets/demo.gif)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-25%20passing-brightgreen.svg)](tests/)
[![Local first](https://img.shields.io/badge/local--first-no%20API%20key-purple.svg)](docs/PRIVACY.md)

## 基于反洗钱图神经网络训练的 Agent Skill<br>李靖提出

> **本项目由李靖（JING）原创提出。**
> 反洗钱里用图神经网络追踪实体与关系：风险沿关系传播、从可疑种子扩散找整个网络、
> 研判处置结果回头训练模型。把同一套方法迁移到个人智能体——
> **智能体已有的全部知识、技能、记忆都放进图里练，相关性沿关系传播，
> 每次任务的成败就是研判反馈。装上以后，智能体会越来越会、越来越熟悉它的主人。**
>
> Originated by **Li Jing (JING)**, based on **anti-money-laundering (AML)
> graph-neural-network training**: entities and typed relations, propagation
> along edges, seed expansion to uncover networks, learning from
> investigator dispositions — transferred to a personal agent, where
> relevance propagates instead of risk, and task feedback trains the brain.

---

## 一句话

给任何智能体装上这个技能，它会先**自动识别主人的东西**（记忆、技能、笔记、对话），
征得同意后**全部吃进去建图训练**，之后干活前先查图、干完把反馈喂回去——
**越用越懂这个人**，而不是每次都从零开始。

## 反洗钱 → 个人智能体：方法迁移对照

| 反洗钱图神经网络 | 个人图神经大脑 |
|---|---|
| 账户、设备、商户等实体节点 | 文档、段落、概念、技能、类目节点 |
| 转账、登录、共享设备等关系边 | 引用、共享概念、所属类目、技能关联边 |
| 风险沿关系传播 | 相关性沿关系传播（PPR + APPNP） |
| 从可疑种子扩散找犯罪网络 | 从查询种子扩散找相关材料（种子召回扩容） |
| 关系权重：哪种关系更可疑 | 关系权重：哪种关系更能代表“相关” |
| 研判处置（确认/排除）回头训练 | 任务反馈（有用/误导）回头训练 |
| 误报压制、负权重 | 干干扰信号压制、负权重重排 |
| 案件证据链可审计 | 每条推荐给出理由、引用 doc_id 可审计 |
| 合规边界：数据不出域、权限受控 | 本地优先：数据不出机器、主人可遗忘 |

## 装上以后，智能体怎么自己开始训练

这是本技能的核心设计，不需要主人手动喂路径：

```mermaid
flowchart TD
    A[安装技能 SKILL.md + MCP] --> B[首次激活：pgnr discover<br/>只读扫描智能体自己的工作区]
    B --> C[清单：记忆/技能/笔记/对话<br/>多少篇、多大、什么类]
    C --> D{主人同意？}
    D -->|否| E[什么都不吃，等主人指定]
    D -->|是| F[pgnr onboard：全部摄入建图<br/>在主人自己的语料上搜权重训练]
    F --> G[冒烟查询验收 + 成熟度报告]
    G --> H[干活前 brain_context 查上下文包]
    H --> I[干完 brain_feedback 喂反馈]
    I --> H
```

识别范围（只读清单，密钥类文件按名排除、永不打开）：

- OpenClaw 工作区（`MEMORY.md`、`memory/`、`skills/`）
- Claude Code 项目记忆与 `CLAUDE.md`、Codex/`AGENTS.md`、Cursor rules
- 通用布局：`memory/`、`skills/`、`notes/`、`knowledge/`、`docs/`、`journal/`
- Obsidian 仓库、ChatGPT 导出（`conversations.json`）

同意门是硬的：`pgnr onboard` 不带 `--yes` 只展示清单、什么都不摄入。

## 快速开始（5 分钟）

```bash
pip install -e .

# 1. 识别主人的东西（只读）
pgnr discover

# 2. 主人同意后：全部摄入、建图、训练、验收
pgnr onboard --yes --rounds 60

# 3. 干活前查上下文包，干完喂反馈
pgnr brain context  --source ~/notes --source ~/skills --state .pgnr --task "准备定价决策"
pgnr brain feedback --source ~/notes --state .pgnr --query "定价" --used notes/pricing.md
pgnr brain profile  --source ~/notes --state .pgnr
```

装进智能体：

```bash
pgnr install --target ~/.openclaw/workspace/skills/personal-graph-neural-brain
# 或把仓库根目录的 SKILL.md 放进你的智能体技能目录，并配置 MCP（见 integrations/）
```

没有主人语料也能先看效果（合成人物演示，第一天 vs 反馈后）：

```bash
python scripts/demo_personal_brain.py
python scripts/run_demo.py
```

## 它怎么“越来越懂”：学习闭环

1. **全量建图**：主人和智能体已有的全部材料——知识、技能、记忆、项目、对话——
   一篇不落进异构图（文档/段落/概念/工具/类目，7 种关系）。
2. **干活前查**：`context_pack(task)` 给智能体一份带引用的简报：主人明确说过的
   偏好与约束、从反馈推断的软信号、最相关材料及每条的理由。
3. **干完喂反馈**：哪些材料帮了忙、哪些误导了——更新文档/类目/概念亲和度，
   并用在线感知机式更新微调重排权重。亲和度会衰减，旧兴趣自然淡出。
4. **显式记忆优先**：主人亲口说的偏好、目标、约束单独存，带出处与置信度，
   永远压过推断。推断永远标注“推断”，并附反馈次数。
5. **可遗忘、可审计**：`forget` 立刻删事实、重置亲和度；`audit` 查记忆冲突与
   过期信念；`doctor` 自检门禁；`backup` 导出状态。主人对“智能体相信什么”有最终控制权。
6. **成熟度可见**：0–100 分衡量材料覆盖+反馈吸收，并告诉主人下一步补什么最有用。
   这是覆盖度，不是意识——文档里写明，不夸大。

## 训练到底练什么（诚实说明）

练的是**图传播检索的组合参数**：关系权重、种子召回、传播强度、特征重排权重，
在主人自己的语料上用留出协议搜索（链接一半建图、一半判分；权重只在验证集学），
外加反馈驱动的在线个性化。它不是反向传播训练神经网络权重——
`docs/ARCHITECTURE.md` 写清了每个部件的数学形式，以及有标注数据时如何换成
可训练 GNN（GCN/GraphSAGE/GAT）。

内部实测（私人语料，不在本仓库）：留出协议下混合检索 Hit@5 43.95%→60.54%、
MRR 27.77%→43.70%；全量 1,384 篇、7,641 轮搜索在 transductive 口径下
Hit@5 90.95%（口径标注见 `docs/ORIGIN_AND_RESULTS.md`，不冒充泛化成绩）。
仓库内合成语料 72 篇、29 个测试问题：Hit@5 0.759（胜向量基线0.724）、Hit@10 0.862最高；小语料搜索有方差，验证集Hit@5 0.821——如实写在报告里，不挑数。

## 接入方式

| 方式 | 入口 |
|---|---|
| Agent Skill | 仓库根 `SKILL.md`（含首次激活协议） |
| MCP 工具 | `pgnr-mcp`：`brain_context/query/remember/feedback/profile/forget` |
| CLI | `pgnr discover/onboard/install/brain ...` |
| Python API | `from pgnr import PersonalBrain, discover, onboard` |

各智能体的配置示例见 `integrations/`，接入细节见 `docs/AGENT_INTEGRATION.md`。

## 隐私与合规边界

- **本地优先**：无网络调用、无遥测、无 API 密钥；状态就是主人目录里一个 JSON。
- **同意门**：发现只读清单；摄入必须主人同意；密钥类文件按名排除、永不打开。
- **仓库不含私人语料**：示例全是合成的。发布自己语料前读 `docs/PRIVACY.md`。
- **可删除**：删掉状态目录即回到“刚认识”，语料本身不动。

## 仓库结构

```
SKILL.md                 技能本体（含首次激活：识别→同意→训练协议）
src/pgnr/
  discovery.py           自动识别 + 同意门 + 摄入训练 + 安装
  personal.py            个人层：反馈学习/显式记忆/画像/上下文包/审计/自检
  pipeline.py            图传播检索核心（PPR/APPNP/种子扩容/权重搜索）
  corpus.py              语料加载与脱敏
  mcp_server.py          MCP 工具服务
  cli.py                 命令行
examples/corpus/         72 篇合成知识语料
examples/persona/        合成人物演示语料
integrations/            各智能体接入配置示例
docs/                    架构/评估/隐私/出处/发布/接入/发现与入职
tests/                   全链路测试
notebooks/               Kaggle 演示
```

## 文档

- `docs/DISCOVERY_AND_ONBOARDING.md` — 识别与入职全流程设计
- `docs/PERSONAL_BRAIN.md` — 学习闭环、画像、遗忘、治理
- `docs/AGENT_INTEGRATION.md` — MCP/CLI/API 接入
- `docs/ARCHITECTURE.md` — 图模式、传播数学、复杂度、可训练 GNN 扩展
- `docs/EVALUATION.md` — 防泄漏评估协议
- `docs/ORIGIN_AND_RESULTS.md` — 出处与内部实测（口径标注）
- `docs/PRIVACY.md` / `docs/PUBLISHING.md` — 隐私与 GitHub/Kaggle 发布
- `docs/COOKBOOK.md` — 菜谱式用法（首次安装/日常闭环/每周维护/出错恢复）
- `docs/TROUBLESHOOTING.md` / `docs/API_REFERENCE.md` / `docs/FAQ_AND_ROADMAP.md`

## v0.3 更智能的点

深度识别（标题/新鲜度/语言构成/推荐/训练时长估计）、推断相似边（独立关系、
权重封顶、不冒充事实边）、去重（精确+近重复）、消息里自动提取偏好（中英文）、
开放事项与已记录决策提取、增量变更检测、同意记录与审计日志、
MMR多样性重排、离线交互图谱导出。

## 种子技能库：装上就有东西练

别人没有我学的东西，拿什么练？所以包里带了 `src/pgnr/seed-skills/`（随pip包一起安装）：21项种子技能，
是我把自己已有的技能蒸馏成的原创技能文档——混合检索、图传播、种子召回、
记忆治理、上下文工程、反洗钱图思维、风险控制、决策框架、错题分析、评估纪律、
安全审计、隐私边界、数据管线、文档手艺、数据可视化、智能体工作流、中文理解、
真实感媒体、项目规划、量化纪律。入职时默认一起摄入训练，智能体同时学会这些打法；
主人的材料靠显式记忆和反馈永远压过种子内容。不想要可 `--no-seed` 关闭。

## 条件任务：去GitHub学AI Agent，越用越好用

装上不只是懂主人，还会自己变强。触发条件（成熟度低/新领域/到期/主人要求）
成立时，智能体跑一轮有界的GitHub学习：八条轨道轮换（Agent框架、记忆、RAG、
多智能体、评估、浏览器智能体、编程智能体、MCP工具），高星优先，
60分以上才采纳，审计许可证/活跃度/能力重复，README存成带出处的学习笔记
入图训练，汇报学了什么/验了什么/接通到哪/还差什么。
学习是读公开文档；装代码跑代码要主人批准。细节见 `docs/GITHUB_LEARNING.md`。

```bash
pgnr learn plan
pgnr learn search --track agent-memory
pgnr learn ingest --repo owner/name
```

## 和同类比，差在哪

| | PGNR（本项目） | 向量记忆库 | 云端记忆服务 |
|---|---|---|---|
| 关系传播（图） | ✅ PPR/APPNP+关系权重 | ❌ 只有相似度 | 部分 |
| 自动识别主人材料 | ✅ 发现+同意门 | ❌ 手动喂 | ❌ |
| 种子技能开箱练 | ✅ 21项 | ❌ | ❌ |
| 去GitHub持续学习 | ✅ 条件任务 | ❌ | ❌ |
| 数据不出机器 | ✅ 本地优先 | 看部署 | ❌ |
| 可遗忘/可审计 | ✅ | 部分 | 部分 |

## 要求

Python ≥ 3.10，NumPy / SciPy / scikit-learn。纯 CPU，无 GPU、无密钥、无网络。

## 许可证

MIT，版权人李靖（JING）。
