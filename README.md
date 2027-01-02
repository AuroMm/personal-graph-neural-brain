# Personal Graph Neural Brain（个人图神经大脑）

![Personal Graph Neural Brain](assets/banner.svg)

![60-second demo](assets/demo.gif)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-25%20passing-brightgreen.svg)](tests/)
[![Local first](https://img.shields.io/badge/local--first-no%20API%20key-purple.svg)](docs/PRIVACY.md)

## 基于反洗钱图神经网络训练的 Agent Skill<br>李靖提出

> **本项目由李靖（JING）原创提出。**
> 反洗钱用图神经网络追踪实体与关系：风险沿关系传播、种子扩散找整个网络、
> 研判结果回头训练模型。同一套方法迁移到个人智能体：相关性代替风险传播，
> 任务成败代替研判反馈。装上以后，智能体越来越会、越来越熟悉它的主人。
>
> Originated by **Li Jing (JING)**, based on **anti-money-laundering (AML)
> graph-neural-network training**, transferred to a personal agent.

**一句话**：装上它，智能体先自动识别主人的记忆、技能、笔记、对话，
同意后全部建图训练；干活前查图，干完喂反馈，越用越懂这个人。

## 反洗钱 → 个人智能体：方法迁移对照

| 反洗钱图神经网络 | 个人图神经大脑 |
|---|---|
| 账户、设备、商户等实体节点 | 文档、段落、概念、技能、类目节点 |
| 转账、登录、共享设备等关系边 | 引用、共享概念、所属类目、技能关联边 |
| 风险沿关系传播 | 相关性沿关系传播（PPR + APPNP） |
| 从可疑种子扩散找犯罪网络 | 从查询种子扩散找相关材料（种子召回扩容） |
| 关系权重：哪种关系更可疑 | 关系权重：哪种关系更能代表“相关” |
| 研判处置（确认/排除）回头训练 | 任务反馈（有用/误导）回头训练 |
| 误报压制、负权重 | 干扰信号压制、负权重重排 |
| 案件证据链可审计 | 每条推荐给出理由、引用 doc_id 可审计 |
| 合规边界：数据不出域、权限受控 | 本地优先：数据不出机器、主人可遗忘 |

## 装上就自己练

```bash
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git"

pgnr discover --deep            # 只读识别：记忆/技能/笔记/对话，列清单
pgnr onboard --yes --rounds 60  # 主人同意后：全部摄入、建图、训练、验收
pgnr brain interview            # 冷启动访谈 5 问，第一天就懂偏好
pgnr brain context --task "准备定价决策"  # 干活前：带出处的上下文包
pgnr learn plan                 # 条件触发：去 GitHub 学 AI Agent
```

- **同意门是硬的**：不带 `--yes` 只展示清单，什么都不摄入；密钥文件按名排除、永不打开。
- **识别范围**：OpenClaw 工作区、Claude Code、Codex、`AGENTS.md`、Cursor rules、
  `memory/`、`skills/`、`notes/`、`knowledge/`、Obsidian、ChatGPT 导出。
- **种子技能**：包里带 21 项，装上就有东西练；主人的材料靠显式记忆和反馈永远优先。
- **越用越懂**：反馈更新亲和度与重排权重；主人亲口说的偏好单独存、压过推断；
  推断永远标注并附依据。`forget` / `audit` / `doctor` 可查可删可自检。
- **持续变强**：成熟度低、进新领域或到周期，自动跑一轮 GitHub 学习
  （八轨轮换、60 分才采纳、审计后入图）；装代码需主人批准。

接入：根目录 `SKILL.md` 放进技能目录，或 `pgnr install --target <技能目录>`，
或 MCP（`pgnr-mcp`）、CLI、Python API、HTTP。主流智能体都能装；
纯聊天产品只能贴方法说明。细节见 `integrations/` 与 `docs/COMPATIBILITY.md`。

## 技术内幕

```
语料 ─ 文档/段落切分 ─ 词+字 TF-IDF → 截断 SVD 嵌入 ─ BM25 统计
     └ 实体（df·idf 筛选）/ 类目 / 人物 ─ 异构图（10 种带权关系边）
查询 ─ 种子召回（BM25/向量/段落峰值，名次融合）
     ─ 种子扩容（实体扩散 bm25x/fusedx、伪相关反馈 Rocchio β=0.5）
     ─ 传播（PPR + APPNP）─ 特征集（名次归一）─ 学习重排（含负权重）─ 结果+理由
```

**图模式**：节点 = 文档 / 段落 / 实体 / 工具 / 类目 / 人物；
关系 = doc–chunk、chunk–adjacent、doc/chunk–entity、doc–tool、doc–category、
doc–doc-fact（显式引用，最强）、doc–doc-similar（推断，权重封顶）、
doc–doc-temporal（同日，门控）、doc–person。邻接对称化后行归一 `Â = D⁻¹A`，
传播即关系加权的随机游走。

**传播**（防过平滑：传送回跳 + 跳数 ≤3 + 嵌入平均余弦监控，塌缩即报警）：

```
PPR:    p = Σ_h (1−α)^h · p₀Â^h          （p₀ = 种子分布）
APPNP:  H ← α·X + (1−α)·ÂH   （×2，X = 原始嵌入）
```

**训练**：坐标上升 + 局部扰动 / 集成 / 全局探索三模式搜索关系权重、α、种子源、
重排权重；目标函数只在验证集算，测试集只判分一次。反馈在线更新走感知机式
微调，亲和度指数衰减。

**评估协议**：事实边一半建图、一半留出判分（held-out），杜绝自证；
指标 Hit@5 / Hit@10 / P@5 / MRR，与向量、BM25、段落峰值、共同实体四基线同表对照。

| 语料 | 协议 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|
| 私人语料 477 篇 | held-out | 43.95% → **60.54%** | 63.23% → **73.09%** | 27.77% → **43.70%** |
| 仓库合成 72 篇 | held-out | **0.759** | **0.862** | 0.545 |

## 诚实说明

- 练的是图传播检索参数（关系权重、种子召回、传播强度、重排权重），
  在主人自己的语料上用留出协议搜索；不是反向传播训神经网络权重。
  数学形式与可训练 GNN 扩展见 `docs/ARCHITECTURE.md`。
- 内部实测（私人语料）：留出协议 Hit@5 43.95%→60.54%、MRR 27.77%→43.70%。
  仓库合成语料：Hit@5 0.759、Hit@10 0.862（小语料有方差，口径见
  `docs/ORIGIN_AND_RESULTS.md`，不挑数、不冒充泛化成绩）。
- 成熟度分衡量材料覆盖与反馈吸收，不是意识。本地优先：无遥测、无密钥、
  数据不出机器，删状态目录即回到“刚认识”。

## 文档

[识别与入驻](docs/DISCOVERY_AND_ONBOARDING.md) ·
[个人大脑](docs/PERSONAL_BRAIN.md) · [架构](docs/ARCHITECTURE.md) ·
[评估协议](docs/EVALUATION.md) · [GitHub 学习](docs/GITHUB_LEARNING.md) ·
[兼容性](docs/COMPATIBILITY.md) · [隐私](docs/PRIVACY.md) ·
[API](docs/API_REFERENCE.md) · [FAQ](docs/FAQ_AND_ROADMAP.md)

要求：Python ≥ 3.10，NumPy / SciPy / scikit-learn。纯 CPU，无 GPU、无密钥。

## 许可证

MIT，版权人李靖（JING）。
