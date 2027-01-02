# Personal Graph Neural Brain（个人图神经大脑）

**基于反洗钱图神经网络训练的 Agent Skill · 李靖提出**

[English version](README.en.md)

![Personal Graph Neural Brain](assets/banner.svg)

![demo](assets/demo.gif)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-149%20passing-brightgreen.svg)](tests/)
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
经同意后摄入、去重并构建异构图，以可训练的图神经网络（GNN）
在主人语料上训练。任务执行前，系统检索带出处的上下文包；
任务完成后，有用/误导反馈直接用于 GNN 参数更新。

**适用范围**：已积累记忆、技能或笔记文件的智能体环境。
**边界**：无本地文件与工具权限的纯聊天产品仅可使用方法说明
（见 `docs/COMPATIBILITY.md`）；推理仍由宿主模型完成，
PGNR 提供记忆检索、关联推理与持续学习层。

## 产品是什么，解决什么

智能体攒下几百上千篇记忆、技能、笔记之后，常见病有四个：

1. **存了用不上**：材料躺在文件夹里，干活时只靠关键词/BM25 搜，
   换个说法就搜不到，相关但没出现关键词的材料永远沉底。
2. **不知道谁和谁有关**：哪篇笔记支撑哪个决策、哪个技能配哪类任务、
   哪个人出现在哪些项目里——这些关系在文件系统里是隐形的。
3. **越用不越懂**：这次用了哪篇、哪篇误导了，下次照样犯；
   主人亲口说的偏好和模型自己推断的混在一起，还会被外部材料覆盖。
4. **不可审计、不可遗忘**：为什么推荐这篇说不清；想让它忘掉一件事，
   删了文件，缓存和亲和度里还留着。

PGNR 的解法是把反洗钱图神经网络的整套纪律搬过来：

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

声明分层，先说清：本项目**借鉴**反洗钱图方法（实体-关系建图、
风险传播→相关性传播、研判反馈→任务反馈、难例挖掘→focal loss、
图结构特征→motif 特征）。**没有**用任何反洗钱数据训练权重，
权重全部在主人自己的语料上学。

## GNN 突触神经网络架构

核心引擎是 `src/pgnr/gnn.py` 的 `RelationGNN`：纯 NumPy、手写反向传播、
Adam 梯度下降，无自动微分框架、无 GPU、无 API 密钥。默认开启
（`SearchConfig.gnn_enabled=True`）；语料里没有可用的事实边时它不启动，
系统退回 BM25/向量种子召回 + 传播对照信号，不假装训过。

把关系门控想成**突触强度**：每种关系是一类突触，强度由训练学；
查询条件注意力是「这次任务里哪类突触该更兴奋」；反馈微调是
用进废退——这只是帮助理解的类比，下面是实现本身。

### 输入层：文本嵌入 + AML motif 结构特征

- 文本：词 TF-IDF（上限 40,000 特征，中英分词：英文词 + 中文
  二/三元组）与字符 TF-IDF（上限 20,000，2–4 gram）拼接，
  截断 SVD 降到 128 维（小语料自动收缩），L2 归一化。
  可选 `sentence-transformers` 后端（需另装，默认不用）。
- 节点嵌入：文档/段落直接用文本嵌入；实体节点取包含它的
  文档/段落嵌入均值；工具/类目/人物节点无文本嵌入（零向量），
  靠消息传递从邻居获得表示。
- **AML motif 特征**（每节点 4 维，缩放 0.5 后拼到嵌入后）：
  ① 对数度（log1p 度数归一化，扇入/扇出因边对称化同值）；
  ② 文档节点的度副本（非文档节点为 0）；
  ③ 关系多样性（该节点连了几种关系 / 10）；
  ④ 文档事实图上的三角形闭合度（邻居之间互连的比例，上限 1）。
  这对应反洗钱里「扇出扇入、关系种类、环路闭合」这类结构信号：
  一个节点在图里长什么样，本身就是特征。查询文本没有图结构，
  motif 列补零。

### 图：6 类节点、10 种关系

节点：`document` 文档、`chunk` 段落、`entity` 实体概念、
`tool` 工具、`category` 类目、`person` 人物（@提及与英文大写
人名，出现在 ≥2 篇文档才建节点，上限 200）。
节点预算默认 35,000：文档、段落、工具、类目先占，实体按
`df·idf` 排名填满剩余预算，文档频率过滤在 `[2, max(80, 0.25·N)]`，
既不要只出现一次的噪声，也不要到处都是的停用词枢纽。

关系（`RELATION_ORDER`，边双向写入）：

| 关系 | 含义 | 怎么来的 |
|---|---|---|
| `doc-chunk` | 文档包含段落 | 分块 |
| `chunk-adjacent` | 相邻段落 | 同文档顺序 |
| `doc-entity` / `chunk-entity` | 共享概念词 | 实体词出现 |
| `doc-tool` | 提到同一工具 | 可选工具清单匹配 |
| `doc-category` | 同一文件夹/类目 | 标签 |
| `doc-doc-fact` | 显式交叉引用 | 文档正文提到另一篇的文件名 stem |
| `doc-doc-similar` | 推断相似 | 嵌入余弦 top-3 且 > 0.5；留出判分边会从中剔除，防泄漏 |
| `doc-doc-temporal` | 同日文档链 | 修改时间同日、组内 ≤10 篇且全语料 ≥3 个不同日期才建 |
| `doc-person` | 文档提到人物 | @提及/人名抽取 |

### 消息传递：3 层、hidden 128、归一化关系门控

```
H0 = X @ W_in  (+ doc_emb，仅文档行；doc_emb 可训练)
每层:  M  = Σ_r gate_r · (A_r @ H)        # A_r 为该关系行归一化邻接
       H' = 0.3·H0 + 0.7·tanh(M @ W_layer)
输出:  z  = L2 归一化的文档行；链路分 = scale·cos(z_a, z_b) + bias
```

- **3 层、hidden_dim=128**（`GNNConfig` 默认；`SearchConfig`
  以 `gnn_layers=3, gnn_hidden_dim=128` 传入）。
- **归一化关系门控**：每种关系一个可训练标量，激活关系之间做
  softmax 并乘以激活关系数，使门控总和恒等于激活关系数。
  门控在固定预算里竞争——一种关系变强必然挤掉别的，
  不会出现某条关系爆炸淹没全图，学完的门控值可直接读
  （`relation_gates()`，也会写进 `model.json`）。
  `doc-doc-fact` 边被排除在消息传递之外：它是要预测的目标，
  喂进去等于把答案抄进输入。
- **teleport 0.3**：每层把 30% 拉回输入投影 H0（APPNP 式），
  防过平滑——层数加深时节点表示不塌成同一个向量。
  训练日志同时记录文档嵌入平均余弦，往 1 漂就是在塌。
- 可训练参数：输入投影 `W_in`、每层权重矩阵 `W_0..W_2`、
  关系门控、可训练文档嵌入 `doc_emb`、链路打分 `scale/bias`、
  以及下面三个头的参数。梯度全部手写解析式，
  `tests/test_gnn.py` 用有限差分逐参数校验（见评估文档）。

### 查询条件注意力：同一个问题，不同关系权重

全局门控回答「哪种关系总体更重要」；注意力回答「对**这个**查询
哪种关系更重要」。实现：分别算出「只开一种关系」时的文档嵌入
（`relation_doc_embeddings`），查询投影经 `W_att/b_att` 产生
关系上的 softmax 权重 α，GNN 分数 = 0.5·全图嵌入分 +
0.5·Σ_r α_r·单关系嵌入分。`W_att` 在主训练后单独训
（`fit_attention`，200 步、lr 0.05，关系嵌入冻结），
目标是锚点文档在注意力混合下得分高于随机文档；
只用训练侧锚点，留出文档不参与。

查询对齐还有一步：原始查询投影向 BM25/向量种子 top-5 文档的
GNN 嵌入质心靠拢（`q + 0.5·centroid` 再归一化），把文本查询点
拉到编码器训出的文档流形上；评估时种子排除查询文档自身，
不让判分文档给自己当锚。

### 多任务三头

主任务之外三个头共用同一个编码器表示，互相正则：

1. **链路预测头（主）**：已知事实边为正例，每正例采 5 个负例，
   focal loss（γ=1.0）——分对的容易链路自动降权，
   梯度集中在难分的边上，这是反洗钱难例挖掘的直接迁移。
2. **类目预测头**（权重 0.3）：文档嵌入 → 所属类目交叉熵。
   只在训练侧文档上训。逼嵌入保留「这篇属于哪个领域」的结构。
3. **反馈/锚点头**（锚点权重 1.0、反馈权重 1.0）：
   查询投影应落在它自己的文档上、远离随机文档（锚点损失，
   校准文本查询投影）；打分里带一个可学习交互项
   `Σ (q⊙z)·W_fb + b_fb`。任务反馈微调走的也是这个头：
   用过的文档拉向查询、被拒的推远。

### 训练过程与防泄漏

- 优化：全批量 Adam（β=0.9/0.999），lr 0.01 余弦衰减到 0.001，
  最多 300 epoch；权重衰减 1e-4 只作用于矩阵与 `doc_emb`。
- 早停：事实边切 20% 做验证，每 10 epoch 看验证链路 AUC，
  60 epoch 无改善停，恢复最佳参数。
- 大语料自动降档：文档 >1,000 时 epoch 上限 160、每关系边采样
  上限 250,000；>2,000 时 100 epoch / 150,000 边。
  确定性采样，同一语料同一结果。
- **两条防泄漏硬规则**：① `doc-doc-fact` 不进消息传递，
  训练边不是自己的输入；② 留出判分边既不做正例，
  也从负采样里排除——模型不会被教成「这条边不存在」。
  锚点头、类目头同样只用训练侧文档。
- 新文档可归纳编码（`encode_new_document`）：不重训，
  投影后直接找 GNN 空间里的近邻。

### GNN 在排序里的位置（说清，不夸大）

GNN 不是唯一信号，是一组重排特征里的主信号。特征包括
`gnn`、`gnn_expand`（查询的实体/人物 GNN 邻居扩查到文档）、
`vector`、`chunk_max`、`bm25`、`entity`、`common_entity`、
`same_cat`、`fused`、`qexp`（伪相关反馈扩查）、`rr20`、
`ppr2`、`appnp2`，全部按查询做排名归一化。
`fused` 本身以 GNN 为主（0.55·gnn + 0.15·bm25 + 0.15·vector +
0.15·chunk_max）。重排权重在验证查询上坐标上升学习
（目标 4 折交叉验证的 Hit@5 + 0.3·MRR，权重可为负），
但有一条构造性约束：`gnn_dominant=True`（默认）时 `gnn` 权重
被强制为全场最高（≥ 次高 + 0.5 且 ≥ 2.5）——这是设计决定，
不是学出来的，写在这里不藏。PPR/APPNP 保留为初始化/对照特征；
BM25/向量是种子召回与冷启动兜底。另外两条默认开启的修正：
枢纽惩罚（传播质量按目标节点度 ^-0.5 打折，防大类目/大实体
枢纽淹没查询）和时间衰减（文档权重半衰期 180 天，
以语料最新修改时间为准，无时间戳不衰减）。

配置搜索（关系权重预设/扰动、PPR α、种子 top-k 至 140、
种子来源、APPNP α、跳数）在验证集上选优：局部扰动 55%、
2–3 成员 PPR 集成 25%、全局探索 20%。测试集只在赢家冻结后读一次。

## 五层逻辑

### 第一层：识别与同意（先清单，后摄入）

`pgnr discover --deep` 只读扫描：OpenClaw 工作区、Claude Code
项目记忆与 `CLAUDE.md`、Codex、`AGENTS.md`、Cursor rules、
`memory/`、`skills/`、`notes/`、`knowledge/`、Obsidian 库、
ChatGPT 导出等布局，列出候选来源、文档数、字节数、被排除的
敏感文件数、语言/新鲜度抽样（`--deep`），并给出全量与骨架
两种摄入的耗时估计。**同意门是硬的**：`onboard` 不带 `--yes`
只展示清单、什么都不摄入；显式 `--source` 也不等于同意，
必须 `--yes` 或已有覆盖这些来源的同意记录。密钥类文件按名
排除、永不打开（哪怕被显式点名）。

### 第二层：建图（摄入、去重、信任分级）

同意后摄入：每篇截断 20,000 字符、清洗、精确+近重复去重
（保留最新一份，去重报告可查）。骨架模式（`--fast`）先只用
标题/类目/实体建图，秒级可用，之后全量 `onboard` 升级，
状态不丢。每篇文档按来源打信任等级——主人亲口说 1.0、
主人文件 0.8、学习笔记/种子技能 0.5、外部材料 0.3，
未知来源按外部算；摄入时扫指令注入话术（中英），命中降信任
并打标，不删内容、不装看不见。种子技能 21 项随包附带
（装上就有东西练），但隔离在自己的命名空间：教方法、
不是主人的生平事实，默认降权/限额，不与主人材料抢位
（`--include-seed-skills` 才全权竞争）。然后按上节建异构图。

### 第三层：GNN 训练（在主人语料上）

事实边一半建图、一半留出判分（held-out 协议，默认）；
GNN 按上节训练，配置搜索与重排权重在验证查询上学，
冒烟查询验收，成熟度分与图统计写进状态。成熟度衡量材料
覆盖与反馈吸收，不是意识，输出里明说。

### 第四层：使用闭环（干活前查、干完喂）

- 干活前：`brain context --task "..."` 给带出处的上下文包——
  显式记忆（主人说过的，压过推断）、推断信号（标注依据）、
  相关材料摘录 + 每条的推荐理由 + `doc_id` + 信任等级，
  受 token 预算约束；分数/置信度低于门槛时返回空包并说明，
  宁可没上下文，不给假装相关的上下文。每个包带 `trace_id`。
- 技能路由：任务嵌入与技能节点在 GNN 空间里匹配，
  推荐该用哪项技能（`recommend_skills`）。
- 干完后：`brain feedback` 喂 used/rejected，或只报
  `trace_id` + 实际引用的 `doc_id`（隐式反馈；展示未引用
  不惩罚——没引用是弱证据）。反馈同时更新四处：
  文档/类目/实体亲和度（衰减、有上限防茧房）、重排权重增量、
  **GNN 编码器本身的增量微调**（25 步小 lr、L2 锚定防灾难性
  遗忘、loss 变差自动回滚）、主题计数。不喂反馈的大脑是静态的，
  Skill 指令把反馈写成任务收尾的一部分。
- 显式记忆：`remember` 存事实/偏好/目标/风格/项目/人物/约束，
  带来源、信任、生效时间；新事实与旧事实冲突时旧的标
  `superseded_by`（双时态），但低信任材料无权推翻高信任事实
  ——外部材料改不了主人亲口说的。冷启动访谈 5 问
  （`brain interview`）让第一天就有偏好可用。

### 第五层：持续学习（条件触发，不乱学）

成熟度低、进新领域、到周期（默认 7 天）或反馈在涨但成熟度
中段时，`pgnr learn plan` 给出有界的学习计划；八轨轮换
（agent 框架/记忆/RAG/多智能体/评估/浏览器/coding/工具），
候选仓库按星数、许可、活跃度、文档打分，**60 分才采纳**，
归档/无许可/能力重复过不了审计门。学习 = 读并存成带引用的
学习笔记入图；装代码是另一回事，需主人批准。
主人材料变化用 `brain changes` 增量感知；实体别名可
`merge-entities` 合并（可逆，`unmerge` 撤销）。

## 评估结果

**全量语料（留出协议，事实边一半建图一半判分）**

| 语料 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|
| 全量 1,936 篇、595 个测试问题 | 43.5% → 64.9% | 48.6% → 75.0% | 30.6% → 46.2% |

箭头前是基线、后是完整系统（下图即全量口径）。
评估协议见 `docs/EVALUATION.md`。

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

对方强项说清：Mem0 生态与托管服务成熟；HippoRAG 学术基准扎实
（海马体启发的知识图谱+PPR）；Graphiti 时序知识图谱与实时
增量更新强；LightRAG 图+向量双层检索、部署快。本项目的差异点
是同意门、技能入图、在主人自己语料上学习权重与 GNN 编码器、
以及可审计可遗忘——不是全面更强，是定位不同。

## 安装与使用全流程

要求：Python ≥ 3.10，NumPy / SciPy / scikit-learn。
纯 CPU，无 GPU、无密钥、核心无遥测、数据不出机器；
GitHub 学习与 HTTP 接口是显式开启的例外。

### 0. 最省事：让智能体自己装

把本仓库的 `SKILL.md` 发给你的智能体，对它说
「按这个 Skill 给自己装上」，它会自己安装、只读识别、
请你确认清单、然后训练。或 `pgnr install --target <技能目录>`
把 `SKILL.md` + 种子技能 + `mcp.json` 写进技能目录。

### 1. 安装

```bash
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git"
# 免安装试识别（需 uv）：
uvx --from git+https://github.com/AuroMm/personal-graph-neural-brain.git pgnr discover --deep
```

或下载发布包离线安装：从
[Releases](https://github.com/AuroMm/personal-graph-neural-brain/releases)
下载 `personal-graph-neural-retrieval-v0.7.0.zip`，解压后在目录内执行
`pip install .`。

### 2. 识别（只读）→ 同意 → 摄入训练

```bash
pgnr discover --deep             # 只读识别：记忆/技能/笔记/对话，列清单+耗时估计
pgnr onboard --yes --rounds 60   # 主人同意后：摄入、去重、建图、GNN 训练、验收
# 语料大先骨架：pgnr onboard --yes --fast   （标题/类目/实体图，之后全量升级）
# 指定来源：  pgnr onboard --yes --source ~/notes --source ~/skills --state .pgnr
pgnr brain interview             # 冷启动访谈 5 问，第一天就记住偏好
pgnr brain doctor --e2e          # 自检 + 隔离状态上跑通写/忆/引/学/忘闭环
```

状态在 `.pgnr/`（`--state` 可改）：同意记录、显式记忆、
亲和度、权重增量、审计日志都在里面，主人拥有。
删状态目录即回到「刚认识」。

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
- **MCP**：`pgnr-mcp`（stdio，7 个工具：`brain_context`、
  `brain_query`、`brain_remember`、`brain_note`、`brain_feedback`、
  `brain_profile`、`brain_forget`）；`pgnr install --mcp-config`
  打印标准 `mcpServers` 片段，`--mcp-config-path <文件>` 合并写入
  不覆盖其他 server。环境变量 `PGNR_SOURCES_JSON`（JSON 路径数组）/ `PGNR_STATE`。
- **HTTP**：`pgnr serve`（默认 127.0.0.1:8765；
  `POST /context /query /remember /note /feedback /forget`，
  `GET /health /profile`）。非回环绑定必须设 `PGNR_TOKEN`，
  请求带 `Authorization: Bearer <token>`——写接口不裸奔。
- **Python API**：`from pgnr import PersonalBrain, discover, onboard`。
- **CLI 检索核心**：`pgnr train --corpus <目录>` /
  `pgnr query --corpus <目录> --model <model.json> --query "..."`，
  对任意 Markdown 语料跑留出协议训练与查询。

主流智能体（OpenClaw、Claude Code、Codex、Cursor、MCP 客户端等）
均可装；每条路线的实测状态见 `docs/COMPATIBILITY.md`，
未实测的宿主不冒充已实测。纯聊天产品只能贴方法说明。

## 命令表

顶层命令：

| 命令 | 作用 |
|---|---|
| `pgnr discover [--deep] [--root …]` | 只读识别主人材料，列清单（不摄入） |
| `pgnr onboard --yes [--source …] [--rounds 60] [--fast] [--no-seed]` | 同意后摄入、建图、训练、验收；无 `--yes` 只展示 |
| `pgnr install --target <技能目录>` / `--mcp-config [--mcp-config-path <文件>]` | 装 Skill / 生成或合并 MCP 配置 |
| `pgnr train --corpus <目录> [--rounds 30] [--protocol heldout\|transductive]` | 检索核心：配置搜索训练，写 model/history/REPORT |
| `pgnr query --corpus <目录> --model <model.json> --query "…"` | 用训好的模型排序 |
| `pgnr serve [--host 127.0.0.1] [--port 8765]` | HTTP JSON API（非回环需 `PGNR_TOKEN`） |
| `pgnr learn plan\|search\|ingest` | GitHub 学习：计划（条件触发）/ 搜轨打分 / 存学习笔记 |

`pgnr brain <动作>`（通用参数 `--source` 可重复、`--state` 默认 `.pgnr`；
不给 `--source` 时读 onboard 记录的来源）：

| 动作 | 作用 |
|---|---|
| `context --task "…" [--top-k 6] [--token-budget 1800] [--min-score] [--min-confidence] [--explore]` | 干活前带出处上下文包 |
| `query --query "…" [--top-k 8] [--explore]` | 排序 + 每条理由 |
| `remember --text "…" [--kind fact\|preference\|goal\|style\|project\|person\|constraint] [--supersedes …]` | 存显式事实（冲突自动标取代） |
| `note --text "…"` | 从一句话抽取并存偏好（中英） |
| `feedback --query "…" --used <id> --rejected <id>` / `--trace-id <id> --used-doc-id <id>` | 反馈学习（亲和+权重+GNN 微调） |
| `profile` | 它相信什么、为什么、成熟度与下一步 |
| `forget --target "…" [--verify]` / `--revoke-source <来源>` | 遗忘事实/重置主题/撤销某来源全部事实，可验证残留 |
| `train [--rounds 60]` | 在主人语料上重搜检索权重 |
| `audit` / `radar` | 记忆治理审计 / 认知巡检（矛盾、污染、过期） |
| `decide --task "…"` | Recall / Clarify / Abstain 三态门：该回忆、该问、还是该闭嘴 |
| `demo [--task "…"]` | 有/无大脑对照 |
| `graph-health` / `merge-entities` / `unmerge` | 孤立/歧义/近重复报告；实体别名合并（可逆） |
| `doctor [--e2e]` | 自检门；`--e2e` 在隔离临时状态跑通完整闭环 |
| `scan` / `growth [--days 30]` / `owner-model` | 认知体检 / 成长日志 / 主人模型页（`--json` / `--out`） |
| `interview [--answers <JSON>]` | 冷启动访谈 5 问 / 记录答案 |
| `changes` | 来源自 onboard 后变了什么 |
| `backup [--out <文件>]` | 导出已学状态（存状态目录外，防重复摄入） |
| `export-graph [--out brain-graph.html]` | 自包含交互式 HTML 图谱视图 |

## 说明与边界

- **训的是什么**：两层都真训。① GNN 编码器参数（投影、层矩阵、
  关系门控、文档嵌入、三头参数、注意力）由手写反向传播 +
  Adam 梯度下降训练；② 传播/重排参数（关系权重预设、种子召回、
  PPR/APPNP 强度、重排权重）在主人语料上用留出协议搜索，
  其中 `gnn` 权重有构造性下限（见架构节，不藏）。
  没有用任何反洗钱数据。
- **没有事实边时**：GNN 不启动、留出评估无从判分，
  系统退回种子召回 + 传播对照信号。文档之间互相引用
  （正文提到对方文件名）越多，图越有东西可学。
- **规模**：文档×文档稠密分数矩阵内存 O(N²)，
  ~5k 篇舒服、~20k 篇需内存余量；再大需换候选生成
  （ANN + 倒排）只在候选子图传播，见 `docs/ARCHITECTURE.md`。
  每篇截断 20,000 字符、过短与近重复去重、实体/人物节点有上限。
- **实体抽取是词项级**，不是 NER；靠主人笔记重复自己的词汇
  工作，领域 NER 可替换接入。人物抽取是 @提及 + 英文大写人名，
  中文人名不抽——这是已知短板，写在这里。
- **成熟度分**衡量材料覆盖与反馈吸收，不是意识。
- **隐私**：核心本地运行，无遥测、无密钥、数据不出机器；
  GitHub 学习（联网搜仓库）与 HTTP 接口是显式开启的例外。
  注入话术扫描是绊线不是证明：命中降信任打标，不删内容。

## FAQ

**这是真的图神经网络吗？**
是。`src/pgnr/gnn.py` 是关系感知消息传递编码器（3 层、
hidden 128、归一化关系门控、查询条件注意力、多任务三头、
focal loss），纯 NumPy 手写反向传播 + Adam，梯度经有限差分
校验。它与传播+重排并存并作为主信号（权重构造性最高），
反馈直接微调编码器。旧版文档说「不是反向传播」——那是
GNN 层落地前的说法，现已同步更正。

**会读我整个电脑吗？**
不会。识别只扫智能体工作区/主目录的已知布局，只读；
密钥类文件按名排除永不打开；摄入必须对具体来源同意。
状态本地，不上传。

**我的智能体已经有记忆/技能了？**
正是为此：已有的记忆、技能、笔记、对话全部入图，
不从零开始。种子技能只是冷启动垫底，主人材料优先。

**多久能懂我？**
第一天：你的材料按关系可查，访谈 5 问存下偏好。
之后成熟度随语料广度、交叉引用、显式偏好、反馈增长；
反馈是最快的杠杆，`profile` 会告诉你下一步补什么。

**能忘吗？**
能。`forget` 删事实、重置匹配亲和、清缓存，`--verify`
报告残留引用；`--revoke-source` 撤销某来源衍生的全部事实
（被它取代的旧事实恢复）；删状态目录整脑重置。审计日志记变更。

**中文材料行吗？**
分词覆盖中文二/三元组与英文，偏好抽取中英都做，
`discover --deep` 报告语言构成。人物节点暂不抽中文人名（见边界）。

**没有交叉引用的语料能用吗？**
能用检索与上下文包（种子召回+传播+GNN 之外的信号），
但 GNN 链路训练与留出评估需要事实边；给重要文档互相引用
文件名，是性价比最高的补法。

## 路线图

- 增量嵌入更新（只重嵌变更文档；分词缓存已落地）。
- 可选 transformer 嵌入 / cross-encoder 重排，
  同一留出协议判分，不换口径。
- 中文人名抽取与领域 NER 实体层。
- 大语料候选生成（ANN + 倒排）替代稠密矩阵。
- 多人多脑严格隔离、逐人同意。
- Watch 模式：来源变更自动吸收，带审计条目。
- 已落地（不再列为计划）：可训练 GNN 核心、时间边与时间衰减、
  人物节点、查询条件注意力、反馈微调编码器、信任分级与防投毒、
  骨架分层摄入、隐式反馈 trace、scan/growth/owner-model 报告。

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
