# Personal Graph Neural Brain（个人图神经大脑）

**基于反洗钱图神经网络训练的 Agent Skill · 李靖提出**

[English version](README.en.md)

![Personal Graph Neural Brain](assets/banner.svg)

![demo](assets/demo.gif)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-220%20passing-brightgreen.svg)](tests/)
[![Local first](https://img.shields.io/badge/local--first-no%20API%20key-purple.svg)](docs/PRIVACY.md)
[![CI](https://github.com/AuroMm/personal-graph-neural-brain/actions/workflows/ci.yml/badge.svg)](https://github.com/AuroMm/personal-graph-neural-brain/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/AuroMm/personal-graph-neural-brain)](https://github.com/AuroMm/personal-graph-neural-brain/releases)

当前版本：**0.7.0**（`pyproject.toml` / `pgnr.__version__`）。

```bash
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git"
pgnr discover --deep   # 只读识别，确认清单后再摄入训练
```

全量语料留出验收（1,936 篇、595 个测试问题）：**Hit@5 43.5% → 64.9% · Hit@10 48.6% → 75.0% · MRR 30.6% → 46.2%**

## 基于反洗钱图神经网络训练的 Agent Skill<br>李靖提出

> **本项目由李靖（JING）原创提出。**
> 反洗钱用图神经网络追踪实体与关系：风险沿关系传播、种子扩散找整个网络、
> 研判结果回头训练模型。同一套方法迁移到个人智能体：相关性代替风险传播，
> 任务成败代替研判反馈。该方法用于个人智能体的记忆与技能管理。
>
> Originated by **Li Jing (JING)**, based on **anti-money-laundering (AML)
> graph-neural-network training**, transferred to a personal agent.

**系统概述**：PGNR 只读识别主人的记忆、技能、笔记与对话，
经同意后摄入、去重并构建异构图，以可训练的图神经网络（GNN） 在主人语料上训练。任务执行前检索带出处的上下文包； 任务完成后，有用/误导反馈直接用于 GNN 参数更新。

**适用范围**：已积累记忆、技能或笔记文件的智能体环境。
**边界**：无本地文件与工具权限的纯聊天产品仅可使用方法说明
（见 [兼容性](docs/COMPATIBILITY.md)）；推理仍由宿主模型完成， PGNR 提供记忆检索、关联推理与持续学习层。

## 产品是什么，解决什么

智能体攒下几百上千篇记忆、技能、笔记之后，常见病有四个：

1. **存了用不上**：只靠关键词/BM25 搜，换个说法就搜不到， 相关但没出现关键词的材料永远沉底。
2. **不知道谁和谁有关**：哪篇笔记支撑哪个决策、哪个技能配哪类任务、 哪个人出现在哪些项目里——关系在文件系统里是隐形的。
3. **越用不越懂**：这次用了哪篇、哪篇误导了，下次照样犯； 主人亲口说的偏好和模型推断混在一起，还会被外部材料覆盖。
4. **不可审计、不可遗忘**：为什么推荐这篇说不清；删了文件， 缓存和亲和度里还留着。

PGNR 把反洗钱图神经网络的整套纪律搬过来：

| 反洗钱图神经网络 | 个人图神经大脑 |
|---|---|
| 账户、设备、商户等实体节点 | 文档、段落、概念（实体）、工具、类目、人物节点；技能以文档节点入图 |
| 转账、登录、共享设备等关系边 | 引用、共享概念、所属类目、技能关联、时间、人物等 10 种类型边 |
| 风险沿关系传播 | 相关性沿关系传播（GNN 消息传递为主，PPR/APPNP 为对照信号） |
| 从可疑种子扩散找犯罪网络 | 从查询种子扩散找相关材料（种子召回扩容、实体/人物邻居扩查） |
| 关系权重：哪种关系更可疑 | 关系门控：哪种关系更能代表「相关」，由梯度在主人语料上学 |
| 难例挖掘：盯住难判的案件 | focal loss：难分的链路权重更高，容易的自动降权 |
| 研判处置（确认/排除）回头训练 | 任务反馈（有用/误导）直接微调 GNN 编码器本身 |
| 误报压制、负权重 | 干扰信号压制、重排权重可为负（如类目边常被压低） |
| 案件证据链可审计 | 每条推荐给出理由、引用 `doc_id`、标注信任等级，可审计 |
| 合规边界：数据不出域、权限受控 | 本地优先：数据不出机器、同意门硬、主人可遗忘且可验证 |

声明分层：本项目**借鉴**反洗钱图方法（实体-关系建图、风险传播→相关性传播、 研判反馈→任务反馈、难例挖掘→focal loss、图结构特征→motif 特征）。
**没有**用任何反洗钱数据训练权重，权重全部在主人自己的语料上学。
映射细节见 [反洗钱方法迁移](docs/aml-to-personal-brain.md)。

## GNN 突触神经网络架构

核心引擎是 `src/pgnr/gnn.py` 的 `RelationGNN`：纯 NumPy、手写反向传播、 Adam 梯度下降，无自动微分框架、无 GPU、无 API 密钥。默认开启； 语料里没有可用的事实边时它不启动，系统退回 BM25/向量种子召回 + 传播对照信号，不假装训过。把关系门控想成**突触强度**：每种关系 是一类突触，强度由训练学；查询条件注意力是「这次任务里哪类突触 该更兴奋」；反馈微调是用进废退——这只是类比，下面是实现本身。

- **输入层**：词 TF-IDF（上限 40,000，中英分词）与字符 TF-IDF （上限 20,000，2–4 gram）拼接，截断 SVD 降到 128 维，L2 归一化； 再拼 4 维 AML motif 结构特征（对数度、文档度副本、关系多样性、 三角形闭合度）。可选 `sentence-transformers` 后端，默认不用。
- **图**：6 类节点（文档、段落、实体、工具、类目、人物）， 10 种关系（`doc-chunk`、`chunk-adjacent`、`doc-entity`、 `chunk-entity`、`doc-tool`、`doc-category`、`doc-doc-fact`、 `doc-doc-similar`、`doc-doc-temporal`、`doc-person`），边双向写入； 节点预算默认 35,000，实体按 `df·idf` 排名填满剩余预算。
- **消息传递**：3 层、hidden 128、归一化关系门控（softmax 乘激活 关系数，门控在固定预算里竞争，学完可直接读）、teleport 0.3 防过平滑； `doc-doc-fact` 是要预测的目标，排除在消息传递之外，不抄答案。

```
H0 = X @ W_in  (+ doc_emb，仅文档行；doc_emb 可训练)
每层:  M  = Σ_r gate_r · (A_r @ H)        # A_r 为该关系行归一化邻接
       H' = 0.3·H0 + 0.7·tanh(M @ W_layer)
输出:  z  = L2 归一化的文档行；链路分 = scale·cos(z_a, z_b) + bias
```

- **查询条件注意力**：全局门控回答「哪种关系总体更重要」，注意力 回答「对**这个**查询哪种关系更重要」；GNN 分数 = 0.5·全图嵌入分 + 0.5·Σ_r α_r·单关系嵌入分，注意力在主训练后单独训（关系嵌入冻结）。
- **多任务三头**：链路预测头（主，focal loss γ=1.0，每正例 5 个负例）、 类目预测头（权重 0.3）、反馈/锚点头（各 1.0；任务反馈微调走这个头）。
- **训练与防泄漏**：全批量 Adam、lr 0.01 余弦衰减、最多 300 epoch、 验证 AUC 早停、大语料自动降档。两条硬规则：`doc-doc-fact` 不进 消息传递；留出判分边既不做正例，也从负采样里排除。
- **排序位置（说清，不夸大）**：GNN 是重排特征组里的主信号， 与向量、BM25、实体、PPR/APPNP 等特征一起按查询排名归一化； `gnn_dominant=True`（默认）时 `gnn` 权重被构造性强制为全场最高 ——这是设计决定，不是学出来的，写在这里不藏。

架构全细节（motif 公式、关系表、注意力、配置搜索）见
[架构文档](docs/ARCHITECTURE.md)。

## 五层逻辑

| 层 | 做什么 | 关键纪律 |
|---|---|---|
| 1 识别与同意 | `discover --deep` 只读扫描已知布局，列候选来源、文档数、耗时估计 | 同意门是硬的：无 `--yes` 只展示清单；密钥类文件按名排除、永不打开 |
| 2 建图 | 摄入、截断 20,000 字符、精确+近重复去重、建异构图；`--fast` 先骨架后全量升级 | 信任分级（主人亲口 1.0 / 主人文件 0.8 / 学习笔记·种子 0.5 / 外部 0.3）；注入话术命中降信任打标；种子技能 21 项隔离命名空间 |
| 3 GNN 训练 | 事实边一半建图、一半留出判分；GNN 训练 + 配置搜索 + 冒烟验收 | 成熟度分衡量材料覆盖与反馈吸收，不是意识，输出里明说 |
| 4 使用闭环 | 干活前 `brain context` 给带出处上下文包（含 `trace_id`）；干完 `brain feedback` 喂引用/有用/误导 | 低分返回空包不装相关；反馈同时更新亲和度、重排权重、GNN 编码器微调（loss 变差自动回滚）、主题计数；显式记忆双时态，低信任无权推翻高信任 |
| 5 持续学习 | 条件触发（成熟度低/新领域/周期/反馈涨）时 `learn plan` 给有界计划，八轨轮换 | 候选仓库 60 分才采纳，归档/无许可/能力重复过不了审计门；装代码需主人批准 |

细节见 [识别与入驻](docs/DISCOVERY_AND_ONBOARDING.md)、
[个人大脑](docs/PERSONAL_BRAIN.md)、[GitHub 学习](docs/GITHUB_LEARNING.md)。

## 评估结果

**全量语料（留出协议，事实边一半建图一半判分）**

| 语料 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|
| 全量 1,936 篇、595 个测试问题 | 43.5% → 64.9% | 48.6% → 75.0% | 30.6% → 46.2% |

箭头前是基线、后是完整系统。评估协议与防泄漏细节见
[评估协议](docs/EVALUATION.md)，起源与口径见 [起源](docs/ORIGIN_AND_RESULTS.md)。

![训练闭环](assets/training-loop.png)

![训练后效果](assets/metrics.png)

## 与同类项目的区别

| 维度 | 本项目 | Mem0 | HippoRAG | Graphiti | LightRAG |
|---|---|---|---|---|---|
| 本地优先 | ✓ 纯本地、无密钥 | △ 可自托管，云版为主 | ✓ 研究代码本地跑 | △ 需图数据库 | ✓ 可本地部署 |
| 同意门（识别→清单→确认才摄入） | ✓ 硬门 | — | — | — | — |
| 可学习权重（在主人语料上训传播/重排参数） | ✓ 留出协议搜索 | — 抽取式记忆 | △ PPR 固定参数 | — | — |
| 可训练 GNN 编码器（梯度下降，反馈直接微调） | ✓ 纯 NumPy 手写反向传播 | — | — | — | — |
| 技能入图（agent 技能作节点参与排序/路由） | ✓ 21 项种子技能 + 主人技能 | — | — | — | — |
| 可遗忘（删事实+重置亲和+清缓存+可验证） | ✓ `forget --verify` | △ 可删记忆 | — | △ 可删节点 | △ 可删文档 |

对方强项说清：Mem0 生态与托管服务成熟；HippoRAG 学术基准扎实； Graphiti 时序知识图谱与实时增量更新强；LightRAG 图+向量双层检索、 部署快。本项目的差异点是同意门、技能入图、在主人自己语料上学习 权重与 GNN 编码器、以及可审计可遗忘——不是全面更强，是定位不同。

## 安装与使用全流程

要求：Python ≥ 3.10，NumPy / SciPy / scikit-learn。 纯 CPU，无 GPU、无密钥、核心无遥测、数据不出机器； GitHub 学习与 HTTP 接口是显式开启的例外。

### 0. 最省事：让智能体自己装

把本仓库的 `SKILL.md` 发给你的智能体，对它说 「按这个 Skill 给自己装上」，它会自己安装、只读识别、 请你确认清单、然后训练。或 `pgnr install --target <技能目录>` 把 `SKILL.md` + 种子技能 + `mcp.json` 写进技能目录。

### 1. 安装

```bash
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git"
# 免安装试识别（需 uv）：
uvx --from git+https://github.com/AuroMm/personal-graph-neural-brain.git pgnr discover --deep
```

或从 [Releases](https://github.com/AuroMm/personal-graph-neural-brain/releases) 下载 `personal-graph-neural-retrieval-v0.7.0.zip`，解压后 `pip install .`。

### 2. 识别（只读）→ 同意 → 摄入训练

```bash
pgnr discover --deep             # 只读识别：记忆/技能/笔记/对话，列清单+耗时估计
pgnr onboard --yes --rounds 60   # 主人同意后：摄入、去重、建图、GNN 训练、验收
# 语料大先骨架：pgnr onboard --yes --fast   （标题/类目/实体图，之后全量升级）
# 指定来源：  pgnr onboard --yes --source ~/notes --source ~/skills --state .pgnr
pgnr brain interview             # 冷启动访谈 5 问，第一天就记住偏好
pgnr brain doctor --e2e          # 自检 + 隔离状态上跑通写/忆/引/学/忘闭环
```

状态在 `.pgnr/`（`--state` 可改）：同意记录、显式记忆、亲和度、 权重增量、审计日志都在里面，主人拥有。删状态目录即回到「刚认识」。

### 3. 日常闭环

```bash
pgnr brain context --task "准备定价决策"          # 干活前：带出处上下文包（含 trace_id）
pgnr brain query --query "上次定价为什么改"        # 排序+每条理由
pgnr brain feedback --trace-id <id> --used-doc-id <doc_id>   # 干完：报实际引用
pgnr brain feedback --query "定价" --used <id> --rejected <id>  # 或显式有用/误导
pgnr brain remember --text "报价先给区间不给单点" --kind preference
pgnr brain profile               # 它相信什么、为什么、成熟度多少
pgnr brain scan                  # 认知体检报告（可分享 markdown）
pgnr learn plan                  # 条件触发：该不该去 GitHub 学一轮
```

### 4. 接入宿主

- **Skill**：根目录 `SKILL.md` 放进技能目录，或 `pgnr install`。
- **MCP**：`pgnr-mcp`（stdio，7 个工具）；`pgnr install --mcp-config` 打印标准 `mcpServers` 片段，`--mcp-config-path <文件>` 合并写入 不覆盖其他 server。
- **HTTP**：`pgnr serve`（默认 127.0.0.1:8765）；非回环绑定必须设 `PGNR_TOKEN`，请求带 `Authorization: Bearer <token>`——写接口不裸奔。
- **Python API**：`from pgnr import PersonalBrain, discover, onboard`。
- **CLI 检索核心**：`pgnr train --corpus <目录>` / `pgnr query --corpus <目录> --model <model.json> --query "..."`。

主流智能体（OpenClaw、Claude Code、Codex、Cursor、MCP 客户端等） 均可装；每条路线的实测状态见 [兼容性](docs/COMPATIBILITY.md)， 未实测的宿主不冒充已实测。接入细节见 [智能体接入](docs/AGENT_INTEGRATION.md)、
[API 参考](docs/API_REFERENCE.md)、[Cookbook](docs/COOKBOOK.md)。

## 命令表

| 命令 | 作用 |
|---|---|
| `pgnr discover [--deep] [--root …]` | 只读识别主人材料，列清单（不摄入） |
| `pgnr onboard --yes [--source …] [--rounds 60] [--fast] [--no-seed]` | 同意后摄入、建图、训练、验收；无 `--yes` 只展示 |
| `pgnr install --target <技能目录>` / `--mcp-config [--mcp-config-path <文件>]` | 装 Skill / 生成或合并 MCP 配置 |
| `pgnr train --corpus <目录> [--rounds 30]` / `pgnr query --corpus <目录> --model <model.json> --query "…"` | 检索核心：留出协议训练与排序 |
| `pgnr serve [--host 127.0.0.1] [--port 8765]` | HTTP JSON API（非回环需 `PGNR_TOKEN`） |
| `pgnr learn plan\|search\|ingest` | GitHub 学习：计划（条件触发）/ 搜轨打分 / 存学习笔记 |
| `pgnr brain context --task "…"` / `query --query "…"` | 干活前上下文包 / 排序+每条理由 |
| `pgnr brain remember --text "…" [--kind …]` / `note --text "…"` | 存显式事实（冲突自动标取代）/ 一句话抽取偏好 |
| `pgnr brain feedback --trace-id <id> --used-doc-id <id>` | 反馈学习（亲和+权重+GNN 微调） |
| `pgnr brain profile` / `scan` / `growth` / `owner-model` | 成熟度与信念 / 认知体检 / 成长日志 / 主人模型页 |
| `pgnr brain forget --target "…" [--verify]` / `--revoke-source <来源>` | 遗忘事实/撤销某来源全部事实，可验证残留 |
| `pgnr brain decide --task "…"` | Recall / Clarify / Abstain 三态门 |
| `pgnr brain doctor [--e2e]` / `audit` / `radar` / `changes` | 自检闭环 / 记忆治理审计 / 认知巡检 / 来源变更 |
| `pgnr brain interview` / `backup` / `export-graph` | 冷启动访谈 5 问 / 导出已学状态 / 交互式 HTML 图谱 |

`pgnr brain` 通用参数：`--source` 可重复、`--state` 默认 `.pgnr`； 不给 `--source` 时读 onboard 记录的来源。全参数见 [API 参考](docs/API_REFERENCE.md)。

## 说明与边界

- **训的是什么**：两层都真训。① GNN 编码器参数由手写反向传播 + Adam 训练；② 传播/重排参数在主人语料上用留出协议搜索， 其中 `gnn` 权重有构造性下限（见架构节，不藏）。没有用任何反洗钱数据。
- **没有事实边时**：GNN 不启动、留出评估无从判分，系统退回种子 召回 + 传播对照信号。文档互相引用（正文提到对方文件名）越多，图越有东西可学。
- **规模**：文档×文档稠密分数矩阵内存 O(N²)，~5k 篇舒服、 ~20k 篇需内存余量；再大需候选生成（ANN + 倒排），见 [架构](docs/ARCHITECTURE.md) 与 [性能](docs/PERFORMANCE.md)。
- **实体抽取是词项级**，不是 NER；人物抽取是 @提及 + 英文大写人名， 中文人名不抽——已知短板，写在这里。
- **成熟度分**衡量材料覆盖与反馈吸收，不是意识。
- **隐私**：核心本地运行，无遥测、无密钥、数据不出机器； GitHub 学习与 HTTP 接口是显式开启的例外。注入扫描是绊线不是证明。 细节见 [隐私](docs/PRIVACY.md)。

## FAQ

**这是真的图神经网络吗？** 是。`src/pgnr/gnn.py` 是关系感知消息
传递编码器（3 层、hidden 128、归一化关系门控、查询条件注意力、 多任务三头、focal loss），纯 NumPy 手写反向传播 + Adam，梯度经 有限差分校验；反馈直接微调编码器。

**会读我整个电脑吗？** 不会。识别只扫智能体工作区/主目录的已知
布局，只读；密钥类文件按名排除永不打开；摄入必须对具体来源同意。 状态本地，不上传。

**多久能懂我？** 第一天：材料按关系可查，访谈 5 问存下偏好。
之后成熟度随语料广度、交叉引用、显式偏好、反馈增长； 反馈是最快的杠杆，`profile` 会告诉你下一步补什么。

**能忘吗？中文材料行吗？** 能忘：`forget --verify` 报告残留引用，
`--revoke-source` 撤销某来源全部事实，删状态目录整脑重置。 中文分词覆盖二/三元组，偏好抽取中英都做；人物节点暂不抽中文人名。

更多见 [FAQ 与路线图](docs/FAQ_AND_ROADMAP.md)、[排障](docs/TROUBLESHOOTING.md)。

## 路线图

- 增量嵌入更新（只重嵌变更文档；分词缓存已落地）。
- 可选 transformer 嵌入 / cross-encoder 重排，同一留出协议判分。
- 中文人名抽取与领域 NER 实体层。
- 大语料候选生成（ANN + 倒排）替代稠密矩阵。
- 多人多脑严格隔离、逐人同意；Watch 模式自动吸收来源变更（带审计）。

装上了？欢迎 Star 支持，并在 Issue 里晒你的成熟度分和语料规模。

## 文档

新手先看：[识别与入驻](docs/DISCOVERY_AND_ONBOARDING.md) ·
[个人大脑](docs/PERSONAL_BRAIN.md) · [架构](docs/ARCHITECTURE.md) ·
[评估协议](docs/EVALUATION.md) · [GitHub 学习](docs/GITHUB_LEARNING.md) ·
[兼容性](docs/COMPATIBILITY.md) · [隐私](docs/PRIVACY.md) ·
[API](docs/API_REFERENCE.md) · [FAQ 与路线图](docs/FAQ_AND_ROADMAP.md) ·
[起源](docs/ORIGIN_AND_RESULTS.md) ·
[性能](docs/PERFORMANCE.md) · [Cookbook](docs/COOKBOOK.md) ·
[排障](docs/TROUBLESHOOTING.md) ·
[反洗钱方法迁移](docs/aml-to-personal-brain.md) ·
[智能体接入](docs/AGENT_INTEGRATION.md)

## 许可证

MIT，版权人李靖（JING）。
