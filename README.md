# Personal Graph Neural Brain（个人图神经大脑）

**基于反洗钱图神经网络训练的 Agent Skill · 李靖提出**

[English version](README.en.md)

![Personal Graph Neural Brain](assets/banner.svg)

![demo](assets/demo.gif)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-79%20passing-brightgreen.svg)](tests/)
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
同意后全部摄入、去重后建图训练；干活前查图，干完喂反馈，越用越懂这个人。

适合谁：已经给智能体攒了记忆、技能或笔记，想让它真正用起这些积累的人。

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

## 装上就自己练（同意后）

不想敲命令？把本仓库的 `SKILL.md` 发给你的智能体，对它说
「按这个 Skill 给自己装上」，它会自己安装、识别、请你确认清单、然后训练。

```bash
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git"

pgnr discover --deep            # 只读识别：记忆/技能/笔记/对话，列清单
pgnr onboard --yes --rounds 60  # 主人同意后：全部摄入、建图、训练、验收
pgnr brain interview            # 冷启动访谈 5 问，第一天就记住偏好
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
或 MCP（`pgnr-mcp`）、CLI、Python API、HTTP。OpenClaw、Claude Code、Codex、
Cursor、MCP 客户端均可装；纯聊天产品只能贴方法说明。
细节见 `integrations/` 与 `docs/COMPATIBILITY.md`。

## 训练过程

![训练闭环](assets/training-loop.png)

![训练后效果](assets/metrics.png)

## 与同类项目的区别（诚实对照）

| 维度 | 本项目 | Mem0 | HippoRAG | Graphiti | LightRAG |
|---|---|---|---|---|---|
| 本地优先 | ✓ 纯本地、无密钥 | △ 可自托管，云版为主 | ✓ 研究代码本地跑 | △ 需图数据库 | ✓ 可本地部署 |
| 同意门（识别→清单→确认才摄入） | ✓ 硬门 | — | — | — | — |
| 可学习权重（在主人语料上训传播/重排参数） | ✓ 留出协议搜索 | — 抽取式记忆 | △ PPR 固定参数 | — | — |
| 技能节点（agent 技能入图） | ✓ 21 项种子技能 | — | — | — | — |
| 可遗忘（删事实+重置亲和+清缓存+可验证） | ✓ `forget --verify` | △ 可删记忆 | — | △ 可删节点 | △ 可删文档 |

对方强项说清：Mem0 生态与托管服务成熟；HippoRAG 学术基准扎实（海马体启发
的知识图谱+PPR）；Graphiti 时序知识图谱与实时增量更新强；LightRAG 图+向量
双层检索、部署快。本项目的差异点是同意门、技能入图、在主人自己语料上
学习权重、以及可审计可遗忘——不是全面更强，是定位不同。

## 诚实说明

- 声明分层：本项目**借鉴**反洗钱图方法（实体-关系建图、风险传播→相关性
  传播、研判反馈→任务反馈）。学习分两层：①传播与重排参数（关系权重、
  种子召回、传播强度、重排权重），在主人自己的语料上用留出协议搜索；
  ②**真 GNN 层**（`src/pgnr/gnn.py`，默认开）：纯 NumPy 手写反向传播 +
  Adam 梯度下降，关系感知消息传递（每种关系一个可训练门控），训的参数是
  输入投影、每层权重矩阵、关系门控、可训练文档嵌入与链路打分尺度；
  训练目标是已知事实边的链路预测（事实边本身不进消息传递，留出判分边
  不参与训练与负采样）。它与传播+重排并存、只贡献一个重排特征，权重由
  验证集学。消融（合成语料 3 seeds）：开 GNN 平均 test Hit@5
  0.787→0.876、MRR 0.542→0.584；loss 曲线、梯度数值校验与完整口径见
  `docs/EVALUATION.md`。**没有**用任何反洗钱数据训练权重。
- 内部实测（私人语料，留出协议）：477 篇时 Hit@5 43.95%→60.54%、
  MRR 27.77%→43.70%；全量 1,936 篇、595 个测试问题时 Hit@5 43.5%→64.9%、
  Hit@10 48.6%→75.0%、MRR 30.6%→46.2%（上图即此口径：事实边一半建图、
  一半判分）。仓库合成语料：Hit@5 0.759、Hit@10 0.862（小语料有方差，
  口径见 `docs/ORIGIN_AND_RESULTS.md`，不挑数、不冒充泛化成绩）。
- 每篇摄入截断 20,000 字符、过短与近重复文档去重，实体与人物节点有上限；
  规模上限与降级见 `docs/ARCHITECTURE.md`。
- 成熟度分衡量材料覆盖与反馈吸收，不是意识。核心本地运行：无遥测、无密钥、
  数据不出机器；GitHub 学习与 HTTP 接口是显式开启的例外。
  删状态目录即回到“刚认识”。

装上了？欢迎 Star 支持，并在 Issue 里晒你的成熟度分和语料规模。

## 文档

新手先看：[识别与入驻](docs/DISCOVERY_AND_ONBOARDING.md) ·
[个人大脑](docs/PERSONAL_BRAIN.md) · [架构](docs/ARCHITECTURE.md) ·
[评估协议](docs/EVALUATION.md) · [GitHub 学习](docs/GITHUB_LEARNING.md) ·
[兼容性](docs/COMPATIBILITY.md) · [隐私](docs/PRIVACY.md) ·
[API](docs/API_REFERENCE.md) · [FAQ](docs/FAQ_AND_ROADMAP.md)

要求：Python ≥ 3.10，NumPy / SciPy / scikit-learn。纯 CPU，无 GPU、无密钥。

## 许可证

MIT，版权人李靖（JING）。
