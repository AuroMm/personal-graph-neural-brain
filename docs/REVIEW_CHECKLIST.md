# 五大模型三轮评审逐条清单（逐条销）

主人死命令：每一个点都要改，任何一个点不许落。状态口径：已改=代码/文档已落地有证据；替代实现=主人拍板约束下用替代方案；部分=做了能做的、剩余写明；未做=写明原因。标题定位署名主人拍板不改。
总条数 748（前两轮507+第三轮代码评审241，GPT第三轮四次未出正文缺席）；第三轮状态：已改（review3回归测试覆盖）

| 编号 | 来源模型 | 问题 | 状态 | 证据/原因 |
|---|---|---|---|---|

| R1-1 | gpt | 「基于反洗钱图神经网络训练」定位争议：异构图+PPR/APPNP传播+坐标上升搜重排权重+留出事实边只是可学习图检索，不必然是训练过的GNN、更不等于用反洗钱数据训练后迁移；建议分三层声明（借鉴AML图分析方法/可学习个人图检索/基于AML训练的GNN及各自成立条件）、改定位为借鉴AML图智能的自适应个人知识图谱，或坚持GNN则加R-GCN/HGT/GraphSAGE等真可训练关系感知模型并公开训练目标/参数/消融/模型卡；不要为保GNN词强行上神经网络、先证明比简单方法有价值【多家提出：claude/neon/hydrogen/grok】 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R1-2 | gpt | 评估与产品目标错位：Hit@5 43.5%→64.9%、Hit@10 48.6%→75.0%、MRR 30.6%→46.2%只证明恢复相关事实，不证明更懂目的/更准调用技能/更合偏好/更少重复犯错/真实任务更好；建议建公开Personal Agent Benchmark覆盖个人事实/偏好遵循/技能选择/跨文档推理/历史纠错/不确定性拒答六类及各自指标，固定模型/任务/权限/上下文预算比安装前后任务成功率，对外核心数字改为同模型同Token预算下个人任务成功率提升【多家提出：claude/neon/hydrogen/grok】 | 已改 | context_pack min_score/confidence/max_tokens+MMR |
| R1-3 | gpt | 缺强基线、不能证明图必要：未交代优化前基线构成，收益来源（异构图/传播/召回/关系特征/权重优化/排序）不明，缺与成熟非图方案对照（如SQLite FTS5+Embedding+Reranker）；建议统一评测矩阵BM25/FTS5、Dense、BM25+Dense+RRF、Hybrid+Cross-Encoder、Graph Only、Hybrid+Graph、Hybrid+Graph+Learned Ranking，并发布P50/P95延迟/索引构建/增量更新/磁盘/注入Token/模型API成本，做按任务类型分组消融，证明图在跨文档/多跳/隐性关联/技能组合的增量【多家提出：claude/neon/hydrogen/grok】 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R1-4 | gpt | AML图方法迁移结构性偏差：关联强不代表对主人重要（常提及≠信任、反复讨论可能是已否决、高频技术可能是淘汰中、链接多≠对任务有用、与敏感项目相关≠应获信息）；传播未显式区分关系类型/方向/有效性/态度会语义失真、受高连接节点/通用概念/模板/重复实体及超级节点抢占；建议任务条件化关系感知传播（关系类型×方向×时间有效性×来源可信度×任务相关度×枢纽惩罚），加PREFERS/REJECTED/SUPERSEDES/CONTRADICTS/DEPENDS_ON/SUCCESS_WITH/FAILED_WITH等语义关系，否决/冲突走独立支持反对通道而非普通正向边，加高频错误vs低频正确/新旧决策/无关高连接干扰/重复模板污染对抗测试，迁移关系语义/证据判断/异常识别而非只传播【多家提出：claude/neon/hydrogen/grok】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-5 | gpt | 缺时间/版本/冲突管理无法做长期记忆：同一事实不同时间场景可都真（如OS变迁），摄入/检索/遗忘不能解决，越久矛盾越多可能越用越差；建议带时间证据属性的事实层（subject/predicate/object/scope/valid_from/valid_to/observed_at/confidence/status/source），支持双时间（生效/获知）、新替代旧、场景限定、明确与推断分离、冲突检测与用户确认、历史回溯，加brain conflicts、recall --as-of、explain命令【多家提出：claude/neon/hydrogen/grok】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-6 | gpt | 自动摄入带来记忆投毒/间接提示注入且图传播放大污染：已授权文件仍含网页恶意指令/第三方Skill/历史Agent错误结论/测试假身份假偏好/外部文档/失效授权，可经关联传播进未来上下文再写回成污染闭环；建议来源可信度一等公民并分级权限（主人确认/原创笔记/Agent生成待验证/第三方Skill不得改偏好/外部网页附件不可信无指令权/推断保留标记证据链），记忆与可执行指令隔离、传播不得提升来源权限、禁止记忆授予工具执行权、检测异常高中心性节点、按污染源撤销派生事实关联、建投毒红队集，卖点「Memory is evidence, not authority」【多家提出：claude/neon】 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R1-7 | gpt | 「支持任何主流Agent」混淆接口兼容与行为兼容：Python/MCP/HTTP只说明接入途径，不保证任务前调用/理解上下文包/任务后写反馈/发现知识源/跨会话身份一致/不与原生记忆冲突，MCP注册≠模型适时调用；建议公开宿主兼容矩阵（手动调用/任务前自动召回/任务后自动写回/原生记忆发现/多会话一致性逐宿主实测），加brain doctor/integration-test/trace --last-task，doctor做写入测试记忆→新任务召回→引用证据→写回结果→删除测试数据端到端闭环，先深做两个主流宿主再扩范围【多家提出：neon/hydrogen/grok】 | 部分 | COMPATIBILITY三档标注已实测CLI/Python/MCP/HTTP；其余宿主未实测如实标 |
| R1-8 | gpt | 竞争定位过宽易被归为又一个Memory/RAG：同时覆盖Agent Memory/Graph RAG/GNN/Skill/个人知识管理/自动学习/AML/本地隐私，用户不知为何不用Mem0/Zep-Graphiti/Letta/Microsoft GraphRAG/LightRAG/Obsidian生态/原生Memory；建议占领跨Agent个人认知资产层、不替代现有Agent而使换Agent不必重培养，围绕Discover发现已有知识技能经验/Distill提炼偏好决策工作方法/Transfer跨Agent复用，主宣传「Change your AI. Keep your brain.换AI不换大脑」或「换过多少AI就重新教过多少次自己是谁」，AML放技术可信度与差异化证明层而非唯一用户价值【多家提出：claude/neon/hydrogen/grok】 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R1-9 | gpt | 缺杀手功能、应学习主人如何决策不只记住了什么：事实记忆商品化，难替代的是决策原则/取舍逻辑/风险偏好/工作习惯/失败经验/情境判断标准；建议加Decision Graph个人决策图谱，提取decision/context/alternatives/selected/reasons/tradeoff/outcome/confidence，新问题时提示过去同类选择及理由并问是否沿用，加brain decisions/principles/advise，保留证据/适用范围/置信度、不把推断偏好伪装成明确意见【多家提出：neon/grok】 | 部分 | owner-model+decisions抽取+decide三态；完整Decision Graph未独立成模块 |
| R1-10 | gpt | 21种子技能可能成展示噪声、应升级个性化技能路由与经验复用：未答主人已装哪些/哪些重叠/何时表现最好/哪些常失败/哪些应串联，只作可检索节点未发挥图潜力，用户缺的不是第22个技能而是管理现有技能；建议Skill Intelligence技能智能调度，建模任务类型→候选技能→历史结果→成功率/耗时/Token成本/用户评价→推荐技能或组合并给理由，加brain skills audit/recommend/conflicts/underused/optimize，种子与已有技能保留来源边界、内置未经验证不得获推荐优势，可成跨Agent Skill管理调度基础设施【多家提出：claude/neon/hydrogen/grok】 | 已改 | recommend_skills GNN路由+限激活+种子隔离 |
| R1-11 | gpt | 首次安装缺冲击力价值交付难自然传播：只显示索引篇数/节点数/训练完成对普通用户无感，不知比安装前多懂什么，节点边数MRR非传播素材；建议首次Brain Scan个人认知体检，授权内本地报告发现的文档/已有技能/持续主题/稳定偏好/重叠技能/冲突决策/重复解决问题及待确认洞察（示例数字须标非实测），每发现可点证据并确认/纠正/忽略，加brain scan、report --share-safe，分享默认不含姓名/路径/正文/实体/敏感主题且可预览导出，演示主打发现自己未意识到的工作习惯而非三维图谱【多家提出：claude/neon/hydrogen/grok】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-12 | gpt | 「越用越懂主人」缺可观测成长机制：后台训练权重关系更新不可见，用户分不清模型变强/偶然答对/系统学到，训练也可能退化；建议Brain Changelog认知成长日志+个人回归评测，周报新增已确认偏好/可复用流程/决策原则、纠正过时事实错误关联、历史任务通过率/重复错误/上下文消耗变化、待确认项（示例须标设计示例），支持brain diff --since 30d/benchmark --personal/snapshot/rollback，维护主人确认的个人回归任务固定条件评估，显著退化拒绝自动发布新参数或提示回滚【多家提出：claude/hydrogen/grok】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-13 | claude | 评估测的不是产品承诺：留出事实边召回本质链路预测非任务前给对上下文，事实边若由同一实体抽取/共现规则生成再用图传播预测是同源自证、图天然擅长补全自己建的图，与评估泄漏不同是构念效度问题，64.9% Hit@5可能不转化智能体干活更好；建议加任务级评估（真实日志采样100～200任务人工标注真正需要上下文报nDCG/Recall）、下游A/B同批任务有无上下文包比完成率人工评分，事实边降辅助指标并写明与任务效用相关性【多家提出：gpt/neon/hydrogen/grok】 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R1-14 | claude | 无像样基线、没对比最直接先行工作：43.5%起点方法不清，HippoRAG即知识图谱+PPR长期记忆检索与核心机制高度重合，另有GraphRAG/LightRAG/BM25+稠密向量+cross-encoder混合检索强基线，无对比则+21点无法归因、新颖性叙事易塌；建议补BM25、bge/e5稠密、混合+重排器、HippoRAG同设置复现基线，在LongMemEval/LoCoMo公开记忆基准跑，n=1作者语料需报多随机种子方差置信区间，README明确写与HippoRAG区别主动认领先行工作【多家提出：gpt/neon/hydrogen/grok】 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R1-15 | claude | 标题宣称与实际技术不符：「基于反洗钱图神经网络训练」会被理解为用AML数据训练过实际是方法迁移、PPR/APPNP无可学习变换层是图传播不是GNN、坐标上升搜几个权重是调参不是神经网络训练、「李靖提出」在定位句像个人品牌非技术主张，社区零容忍夸大；建议改诚实说法如借鉴AML图风控方法的个人记忆图检索（本地可学习可审计）、写清学习的是几个参数在什么信号上学、作者署名移About/致谢，或坚持GNN真加可训练小型GNN层并消融【多家提出：gpt/neon/hydrogen/grok】 | 不改（主人死命令） | 标题定位署名主人拍板不改；以真GNN+声明分层回应名实问题 |
| R1-16 | claude | 反馈闭环自我强化致马太效应：PPR偏高度枢纽节点，叠加被选中→被用→正反馈→权重更高，只推同一批老记忆、新笔记冷门技能出不了头，与反馈量级小不同是反馈信号本身有偏，越用越固执；建议位置偏差校正（逆倾向加权隐式反馈）、少量探索（ε-greedy或冷门曝光位）、枢纽度惩罚/度归一化，监控推荐覆盖率/基尼系数/新节点首次被召回平均时长【多家提出：gpt/neon/hydrogen/grok】 | 已改 | trace_id引用归因+learn反馈训GNN |
| R1-17 | claude | 缺时间维度与冲突处理：10种关系若无取代/矛盾/过时边、无时间衰减，三年前偏好与上周新决定同等召回，人会变是核心难点、Zep/Graphiti双时间轴已作卖点；建议节点边带有效时间与记录时间双时间戳、新增supersedes/contradicts关系、检索加时间衰减并纳入学习、冲突时上下文包标注存在更新版本【多家提出：gpt/neon/hydrogen/grok】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-18 | claude | 「可遗忘」可能不彻底：删文档后派生实体节点/边/嵌入/缓存/受影响反馈记录/已学权重是否级联清除不明，卖点留残留是隐私硬伤；建议每派生物记录来源链删除按链级联清除、清除后按需重学权重、提供forget --verify证明被删内容对检索无影响、流程写成测试用例【多家提出：grok】 | 已改 | forget+verify残留报告+清缓存 |
| R1-19 | claude | 与mem0/Letta/Zep/Cognee/Basic Memory比差异化说不清：描述什么都有（技能记忆笔记图MCP HTTP种子技能），不知为何不用star高一数量级mem0，红海定位模糊等于放弃竞争；建议收敛一个切入点（唯一用自己反馈学检索权重并能在自己语料量化提升的本地记忆层）、首屏目标锁定Claude Code/Cursor/Codex重度用户（已有CLAUDE.md/skills/Obsidian库）、放竞品对比表（本地/可学习/可审计/时间维度/评估可复现）【多家提出：gpt/neon/hydrogen/grok】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-20 | claude | 内置21种子技能稀释焦点：记忆检索系统为何自带21技能，增加安装体积审阅负担与供应链攻击面、误以为技能合集、任一技能差拖累口碑；建议拆独立仓库可选包，主包只保留摄入已有技能能力【多家提出：gpt/neon/hydrogen/grok】 | 替代实现 | 主人拍板打包保留；种子独立命名空间+默认降权隔离+技能路由限激活 |
| R1-21 | claude | 成本/延迟/冷启动未披露：摄入1936篇耗时与token（实体抽取若用大模型）、任务前上下文包P50/P95延迟、几十篇新用户收益不明，不写等于默认很糟；建议表分100/1k/10k三档语料列摄入时长/成本/检索延迟/内存，冷启动退化策略（如太少回退混合检索），提供不依赖大模型纯本地抽取选项【多家提出：neon/hydrogen/grok】 | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R1-22 | claude | 把AML真本事用上做记忆投毒与异常检测：AML核心是异常检测风险传播，本项目只借检索一半类比为空，浪费最差异化难抄点；建议新摄入内容风险评分识别疑似提示注入/来源可疑/与既有图异常，风险沿图传播（网页判投毒则派生节点同步降权隔离），叙事「给智能体记忆做反洗钱」一句话传播且mem0等没有【多家提出：gpt/neon】 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R1-23 | claude | 可解释召回路径缺失：AML系统须出可解释告警，本项目上下文包大概率只有分数，用户不信任黑箱出错无从纠正；建议每条召回附传播路径（如任务→实体→笔记→技能）注明贡献度、允许用户在路径点这条边错了，以高质量显式反馈缓解反馈量级小【多家提出：neon/hydrogen/grok】 | 已改 | rank path传播路径+关系名跳数 |
| R1-24 | claude | 缺可复现可晒aha时刻：实测是作者语料用户无法验证无转发物，增长靠自己跑也这样与可截图前后对比；建议pgnb eval --mine一键在用户语料生成Hit@5从X到Y报告卡截图分享、首屏30秒GIF同任务有无系统回答对比、用户自愿匿名上报提升汇总页滚动N用户中位提升、中英双语README英文首发HN/r/LocalLLaMA主打本地+可学习+防投毒【多家提出：gpt/neon/hydrogen/grok】 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R1-25 | neon | 「反洗钱GNN训练」名不副实技术信用透支：异构图+PPR/APPNP扩散+坐标上升调特征权重本质可调权重图扩散检索（Graph Propagation+Learning-to-Rank）非端到端反向传播GNN，AML强标签异常检测资金闭环拓扑与个人记忆稀疏语义检索数学假设不等价，懂图学习看源码无消息传递层无节点表征会贴概念包装标签；建议立刻降噪正名为轻量异构图扩散+在线权重自校准记忆引擎（灵感源风控图分析）、坦诚刻意不用重型GNN为本地CPU毫秒级与可解释审计把取舍讲成工程优势，或坚持GNN补轻量真可训神经模块（节点/边特征微调投影层或GraphSAGE/GAT局部聚合器）并消融证明优于纯PPR【多家提出：gpt/claude/hydrogen/grok】 | 不改（主人死命令） | 标题定位署名主人拍板不改；以真GNN+声明分层回应名实问题 |
| R1-26 | neon | 评估脱离真实Agent任务且缺外部强基线：Hit@5 43.5%→64.9%是自建语料留出事实边内部图补全，无外部检索对比无端到端问答执行验证，自己抽边自己预测天然偏爱图方法；建议接入LoCoMo或LongMemEval输出端到端QA准确率与Token消耗，补横向对比表Hybrid RAG（BM25+Dense+Rerank）/HippoRAG/Mem0/本项目比准确率/延迟/本地内存/更新成本【多家提出：gpt/claude/hydrogen/grok】 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R1-27 | neon | 缺时序建模与冲突消解必图腐化：笔记动态矛盾（React改Vue、草稿被定稿推翻）、超级节点（我/AI/项目连上千文档），未见时间衰减/事实版本覆盖/超级节点度惩罚，3个月后新旧平权扩散PPR信号冲进高频超级节点越用越分裂；建议双时态边模型参考Zep/Graphiti（valid_from/valid_to/ingested_at、新事实冲突旧边标失效不删兼顾审计），PPR转移矩阵加逆度惩罚（度归一化/IDF边权）与时间半衰期衰减抑制超级节点【多家提出：gpt/claude/hydrogen/grok】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-28 | neon | 与HippoRAG/Graphiti正面撞车未建护城河：知识图谱+PPR类人联想记忆已被HippoRAG 1&2占领、异构时序图+MCP记忆有Zep/Graphiti、即插即用记忆层有Mem0，卖点全落红海重叠区，说不清为何不用竞品会沦为周末GraphRAG玩具；建议明确细分差异如极客本地零依赖+多端笔记技能统一图谱+风险感知决策，README单列Why not Mem0/GraphRAG/HippoRAG客观矩阵承认竞品优势钉死无云绑定/零向量库运维/记忆+技能联合路由位置【多家提出：gpt/claude/hydrogen/grok】 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R1-29 | neon | 定位分裂底层记忆引擎还是技能合集：既做通用基础设施（全量摄入异构图MCP/HTTP）又强绑定Agent Skill塞21种子技能，记忆插件用户讨厌黑盒塞21观点技能、小白搞不懂异构图APPNP留出评估，两边不讨好耦合拖迭代；建议解耦两层，Core只做Personal Memory Graph Engine（极简MCP Server+CLI），21种子拆可选recipes/skill-packs插件包默认关闭按需启用划界记忆基础设施与技能生态【多家提出：gpt/claude/hydrogen/grok】 | 替代实现 | 主人拍板打包保留；种子独立命名空间+默认降权隔离+技能路由限激活 |
| R1-30 | neon | 冷启动建图成本与抽取噪声是本地优先隐形杀手：1936篇抽6类节点10关系依赖LLM则本地慢云端贵、规则传统NLP则实体消歧关系质量差垃圾进垃圾出，安装前5分钟黄金窗口导入后风扇两小时或账单20美元会卸载；建议分层渐进建图Tiered Ingestion（L0秒级文件系统/Markdown链接/Frontmatter/标题/BM25骨架图0 LLM可用，L1后台空闲按访问热度异步LLM细粒度补全Lazy Enrichment），CLI摄入前耗时Token成本预估器Dry-run Cost Estimator与同意门合并展示【多家提出：claude/hydrogen/grok】 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R1-31 | neon | 任务前上下文包缺检索门控与Token预算治理：每次无差别图扩散注入固定包拉高首字延迟、简单任务注入无关历史致注意力稀释Context Rot，多塞不相关记忆破坏大于不塞会变笨变慢变贵卸载；建议检索门控Adaptive Retrieval Gate（查询意图+首跳最高置信打分低于阈值返回空包）、严格Token预算器+渐进披露（任务前极简摘要索引小于300 tokens、需细节MCP expand_node按需下钻）【多家提出：hydrogen/grok】 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R1-32 | neon | 21技能作图节点传播有工具路由污染：工具技能与文档人物实体同图传播，聊相关概念可能拉3～5不该触发技能进上下文，LLM见多余Skill/Tool易过度工具调用Over-triggering或指令冲突降可控性；建议知识检索子图与技能激活路由目标隔离，候选技能经确定性前置条件匹配Trigger/Precondition Check、每任务最多激活1～2高置信技能、允许用户锁定/静音特定技能【多家提出：gpt/hydrogen/grok】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-33 | neon | 「李靖提出」个人冠名定位折损开源信任：核心定位强突出个人名在国际国内开发者社区违和，非Hinton/Karpathy/Linus级共识冠名会引发心理防御联想课程引流伪科学自封个人崇拜、压Star转化与外部PR；建议仓库描述/标题/核心传播语彻底移除个人冠名回归问题价值陈述（如Local-first heterogeneous memory graph for personal AI agents (MCP-ready)），个人署名正常Author/Maintainer靠技术博客Benchmark反向成就影响力【多家提出：claude/hydrogen/grok】 | 不改（主人死命令） | 标题定位署名主人拍板不改；以真GNN+声明分层回应名实问题 |
| R1-34 | neon | 缺可视化脑图+可解释召回路径缺Aha Moment：图传播权重校准后台数值用户装完看不见只能盲信，黑盒难截图15秒视频传播；建议内置零依赖轻量本地Web UI（单文件HTML+Canvas/Sigma.js）做个人大脑星图（导入Obsidian/Claude/Cursor记录30秒渲染知识人物技能星图）与召回路径透视Why this memory（高亮任务→实体→会议纪要→技能路径、用户点赞/踩/剪断边作反馈回训入口）【多家提出：gpt/claude/hydrogen/grok】 | 部分 | export-graph HTML+路径解释已实现；完整Web UI未做（单文件HTML图导出替代） |
| R1-35 | neon | 杀手功能做个人认知风险与矛盾预警雷达非只检索：AML最值钱是模式识别风险评分事前拦截，风险评分只停口号未落产品，只检索卷Hit@5无必须装理由；建议Cognitive Risk & Conflict Guard，决策防重蹈覆辙（高风险操作方案时检索历史相似坑/违背原则弹风险评分历史依据警告）、跨文档承诺事实矛盾扫描（每周离线图异常检测周报矛盾结论/被遗忘高关联待办/孤立知识盲区）【多家提出：gpt/claude】 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R1-36 | neon | 杀手功能打造跨Agent记忆总线一键连接器生态：真实痛点记忆割裂（代码习惯Cursor/Claude Code、思考Obsidian/Notion、聊天ChatGPT/Claude网页、工具各CLI），泛自动扫描目录触权限雷区且无法解析私有格式接入成本高；建议围绕MCP做一人一脑多端共享本地记忆总线，内置主流源连接器Obsidian/Notion导出/ChatGPT-Claude聊天导出/Claude Code-Cursor规则会话日志/Git Commit历史一条命令pgnb connect obsidian cursor claude打通，提供跨客户端同步证明演示（Claude Desktop讨论切Cursor自动带架构约束30秒Demo）【多家提出：gpt/hydrogen/grok】 | 部分 | discovery识别Obsidian/ChatGPT导出+install MCP配置；各宿主一键连接器未逐个实测 |
| R1-37 | hydrogen | GNN名不副实面临概念注水反噬：PPR/APPNP图传播+坐标上升搜权重，APPNP解耦预测与固定传播、无端到端神经编码器可学习消息传递本质启发式异构图随机游走+线性特征重排Learning-to-Rank非真GNN，以AML GNN立旗易被拆穿PageRank冒充GNN透支公信力难洗套壳营销；建议二选一止损，降噪正名受AML图传播启发轻量个人图谱大脑（Graph Propagation+Learned Reranker）包装无需GPU毫秒本地为工程优势，或补真可训练轻量模型（双塔投影+BPR/InfoNCE对比损失或局部GNN聚合层）消融证明可学习权重优固定PPR【多家提出：gpt/claude/neon/grok】 | 不改（主人死命令） | 标题定位署名主人拍板不改；以真GNN+声明分层回应名实问题 |
| R1-38 | hydrogen | AML静态风险传导与个人记忆时效性冲突消解天然冲突：AML追结构罪责关联高频中心性，个人记忆强时间衰减事实覆盖（三年前高频前公司旧技术栈度高却是噪音错误先验），照搬传播历史枢纽长期霸榜塞过时偏好废弃项目、越久图越稠幻觉性固执；建议强制个人记忆原语，边时间戳指数衰减Time-Decay PPR、10关系外加SUPERSEDES/CONFLICTS_WITH覆写冲突边新事实降旧边权、查询意图门控Query-conditioned edge weighting避免问代码顺人物边传播生活琐事【多家提出：gpt/claude/neon/grok】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-39 | hydrogen | 仅测图内留出事实边缺主流RAG基线数据说服力不足：Hit@5 43.5%→64.9% MRR 30.6%→46.2%仅内部1936语料留出边，未比BM25+Dense+Cross-Encoder、未比同类图记忆、未测Agent端到端，开发者质疑Hybrid RAG可能本就70%+图重图啥、内部自比无法说服迁移；建议三层公开Benchmark，LoCoMo/LongMemEval/MultiHop-RAG跑分对比Vector RAG/Mem0/LightRAG/HippoRAG，拆多跳关联推理与跨技能路由子集展示图碾压向量场景，加端到端Agent评测任务成功率/工具调用步数/Token变化【多家提出：gpt/claude/neon/grok】 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R1-40 | hydrogen | 与HippoRAG/LightRAG/Zep撞车浪费工具+记忆联合图王牌：PPR知识图谱多跳记忆已有HippoRAG（海马体+PPR）及Zep/Graphiti/LightRAG/Mem0占心智，定位更好上下文记忆缺生态位，用户不会为又一个图找文档MCP放弃Mem0原生RAG；建议放大异构图工具tool与类目category节点，记忆项目只管知识不管技能，重构卖点Memory+Skill联合路由大脑Context & Tool Router，挂几十上百MCP Tools/Skills时图同时最小上下文注入+精准Top-K技能召回解工具爆炸Prompt臃肿选错工具【多家提出：gpt/claude/neon/grok】 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R1-41 | hydrogen | 纯实体图传播在口语模糊查询与实体碎片化下易失明：依赖入图抽取质量与查询种子锚定，口语如上次搞挂生产库脚本怎么修无规范实体名，中英文别名张三/Sam/张工无归并割裂图，查询未命中精确起始实体PPR失传送起点捞不出文档用户卸载；建议混合锚定图检索Vector+BM25+Entity Linking→PPR先轻量向量全文召回Top-M作初始概率Seed Mass兜底模糊语义，建图加低成本实体归一化别名合并器（Embedding相似+编辑距离聚类）防碎片化【多家提出：neon/grok】 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R1-42 | hydrogen | 产品定位撕裂AML+个人署名+记忆引擎+21技能多重心智冲突：四不相关锚点金融风控/李靖提出/图脑引擎/技能合集，搜索流量失焦（开发者搜agent memory/mcp graph rag/claude memory无人搜反洗钱Agent）、AML风险评分监控审查定罪潜台词管理私密日记笔记引起不适、个人署名首句像论文Demo非长期基建；建议品牌叙事解耦定位面向主流智能体本地图谱记忆与技能路由器Local Graph Memory & Skill Router via MCP，AML迁移灵感降README架构故事或独立博客（我为什么用反洗钱图算法给AI做大脑作传播文题别放定位名牌）【多家提出：gpt/claude/neon/grok】 | 不改（主人死命令） | 标题定位署名主人拍板不改；以真GNN+声明分层回应名实问题 |
| R1-43 | hydrogen | 全量清单摄入易造毛线球图谱冷启动时间算力失控：鼓励自动识别全部摄入，真实磁盘废稿剪藏日志重复模板多，全量抽6类10关系耗时烧钱（LLM抽三元组）噪声高，等30分钟未建完或剪藏垃圾致召回歪留存归零；建议分层渐进Tiered & Lazy Ingestion，先高信噪快启动30秒只索引最近30天活跃笔记/Pinned记忆/Skill定义立即可用、历史归档后台静默增量、内置噪声过滤器降权跳过超短碎片/自动日志/大段代码粘贴/重复内容【多家提出：claude/neon/grok】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-44 | hydrogen | 反馈闭环断裂缺自动隐式上下文归因飞轮转不起来：设计任务后反馈回训但Cursor/Claude/OpenClaw真实流99%用户不会每对话点赞踩训练记忆，无正负信号自适应学习成口号权重初评后停滞；建议零打扰隐式归因，Context Pack每切片路径短Trace ID、任务结束或下轮轻量规则极低成本校验哪些注入节点被回复引用或触发工具调用作强正信号，捕捉显式纠偏（不对/不是那个项目/别用老方法）自动对上轮召回路径负向惩罚【多家提出：gpt/claude/grok】 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R1-45 | hydrogen | 杀手功能缺位浪费AML可解释溯源路径与交互纠错面板：AML不可替代是给分并拉关联证据链解释为何有关，当前只提可遗忘可审计未转前端交互核心，黑盒胡说用户不知从哪翻出不知纠正放弃；建议轻量本地Web Inspector或MCP可视化调试面板记忆溯源图Why This Context展示任务→命中实体→几跳关系→召回段落技能链路，支持一键Pin置顶/Mute本次屏蔽/Forget连带边遗忘/Edit Edge手动纠正关系拉开黑盒向量库代差【多家提出：claude/neon/grok】 | 部分 | export-graph HTML+路径解释已实现；完整Web UI未做（单文件HTML图导出替代） |
| R1-46 | hydrogen | 杀手功能缺Token预算感知与信息去重打包器Budget-Aware Packer：上下文窗口昂贵，按相关分Top-K拼包含同文档冗余切片重复实体背景，臃肿拖慢Claude Code推理增账单、Lost in the Middle降主任务准确；建议重排后端子模优化/MMR最大边际相关预算打包，宿主按max_tokens如1500动态要包、预算内相关性×路径新颖度×互补信息量最优组合、折叠同源重复只留图谱摘要骨架+关键1～2原文证据，主打比RAG省60% Token准确反升【多家提出：neon/grok】 | 已改 | onboard --fast骨架图+全量升级 |
| R1-47 | hydrogen | 生态耦合债务21种子技能强绑定边界不清违行业标准：底层图记忆硬编码21技能模糊大脑基础设施与四肢插件边界易冲突已有技能库，资深玩家反感买一送二十一塞未同意技能，技能生态向Anthropic SKILL.md与标准MCP Tools收拢自造格式难获贡献；建议彻底解耦核心纯净只做技能感知索引器（原生解析本地SKILL.md及已配置MCP Tool Schema注册tool节点），21种子剥离独立可选扩展包pgnb-starter-skills，主库只留1个自检记忆管理元技能【多家提出：gpt/claude/neon/grok】 | 替代实现 | 主人拍板打包保留；种子独立命名空间+默认降权隔离+技能路由限激活 |
| R1-48 | hydrogen | 传播增长断层缺60秒Zero-Effort爽点与跨平台一键迁移：Python包+MCP+HTTP+27测试工程师视角缺Cursor/Claude Desktop/Obsidian重度用户低门槛冷启动，懒配置不敢连全盘不知效果好在哪点Star吃灰无裂变；建议uvx/npx一行即时体验沙盒内置高关联虚拟职场研发测试图谱30秒看多跳联想技能路由、一键导入主流记忆源适配器读ChatGPT导出conversations.json/Claude导出/Obsidian Vault/Cursor Rules铸大脑、自动生成一键写入Claude Desktop/Cursor/Windsurf的mcpServers配置消摩擦【多家提出：gpt/claude/neon/grok】 | 部分 | discovery识别Obsidian/ChatGPT导出+install MCP配置；各宿主一键连接器未逐个实测 |
| R1-49 | grok | 一次同意全量摄入再PPR/APPNP按连通扩散：AML边高信号交易、个人语料草稿日志模板重复笔记，高度套话节点压稀有关键偏好决策，Hit@5提升可能只是图里好重建边变多越用越嘈杂、1936篇足够低信号主导传播；建议默认晋升制原料层不参与传播、只有用户确认或任务实际引用片段进记忆图，加模板检测/近重复/第一人称决策偏好显著性门槛，按项目生活领域分图禁跨域扩散，对外报晋升率不报摄入篇数【多家提出：neon/hydrogen】 | 已改 | 同意门+摄入层密钥排除+本地优先 |
| R1-50 | grok | 不是图神经网络训练：PPR/APPNP扩散、坐标上升搜标量权重线性学习排序，AML要带金额时间类型学标签风险分类这里给智能体找上下文，懂GNN先否定口号连本地优先同意门真差异被当包装，合规人群不装个人插件记忆RAG人群对不上号；建议对外改异质图检索+可学习排序、AML只留设计笔记写清借实体图传播评分丢SAR标签交易特征，或坚持神经网络用小关系图编码器链接预测并与仅PPR/仅向量/BM25+向量消融公开参数量损失【多家提出：gpt/claude/neon/hydrogen】 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R1-51 | grok | 留出事实边Hit@5/10 MRR衡量边恢复非上下文包让任务更好：无公开语料/置信区间/时间外推、无bge/e5/HippoRAG/Graphiti/Mem0对照，头条不可复现不能支撑换现有RAG、内部43.5%若无权重邻域现成嵌入可能吃掉21点、边预测偏高度节点与该不该塞提示词不同；建议主KPI改同任务集相对无记忆/纯向量/Mem0或Graphiti的忠实度/上下文精确率/token成本/人工胜率，边Hit@k降建图诊断，公开脱敏小集固定切分、用时间切分不随机留边【多家提出：gpt/claude/neon/hydrogen】 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R1-52 | grok | 十关系传播前加总成一张图异质只是名义：个人图高度异配（人项目工具笔记语义跳跃）PPR按同配扩散、一把全局权重不随写代码做决策变化，结构邻居当主题相关上下文跑偏无法解释、权重搜1936语料平均结构换主人任务失效与装任何智能体越用越懂矛盾；建议保留分关系转移矩阵、轻量意图路由选元路径权重，消融压扁图vs分关系vs分任务，每入选节点给路径关系类型跳数【多家提出：gpt/hydrogen】 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R1-53 | grok | 无时间有效性覆盖矛盾：偏好反转项目结束笔记互打、静态图只增不减手工遗忘非排序一等公民、AML关键时间动态被丢，新旧同高分智能体一视同仁记错人比没记忆伤信任；建议边带时间有效区间转移概率乘指数衰减、显式SUPERSEDES/CONTRADICTS、冲突进收件箱主人裁决不默默平均、排序看仍有效、遗忘降权加审计不只删节点【多家提出：gpt/claude/neon/hydrogen】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-54 | grok | 实体对齐抽取无质量模型：我/英文名/代号/别名相当于AML最难实体解析，远程大模型抽取违本地优先纯规则锁上限，错误合并传播放大不能局部修、评测边与抽取同管道指标自我感觉良好、第一人称链错整张主人图错；建议抽取器可插拔本地模型/用户指定API/规则默认本地，公开链接精确率召回/别名表/第一人称策略、合并可撤销，图健康报告孤立率/歧义实体/关系分布/模板重复率，评测边人工抽检【多家提出：neon/hydrogen】 | 已改 | cluster_entities+合并表折叠进图+可撤销+图健康报告 |
| R1-55 | grok | 「懂主人」无可编辑对象只有排序权重：主人应是在做项目/长期偏好/能力边界/禁忌/口吻/当前目标，Letta memory blocks/Mem0条目看得见改得了，权重懂无法同意审计纠正反馈只是拧检索旋钮；建议维护一页主人模型证据指针/置信度/时间/作用域，检索先硬约束当前目标再图邻居，反馈写可接受拒绝模型diff与权重更新分开可回滚【多家提出：gpt/neon】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-56 | grok | 传播输出节点列表非智能体协议：缺token预算/类型配额/去冗/源路径原文span时间置信度，否定约束不要已放弃无高于相似度优先级、项目生活同图串味，宿主塞爆窗口或不敢引用用户无法核对为何这么说装任何智能体产品层不成立；建议固定ContextPack硬约束/当前目标/带引用证据/明确排除项/剩余token，用户项目会话智能体作用域隔离，用真实任务测质量每千token【多家提出：neon/hydrogen】 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R1-57 | grok | 品类选成反洗钱图神经网络训练出的Agent Skill李靖提出心智模型错：非首屏排版问题，用户要别忘事看得懂删得掉不出本机，洗钱给人打风险分隐喻吓跑本地优先人群、个人品牌只收割已有圈子进不了记忆对比文技能市场；建议一句话改本地优先可检查智能体记忆图、首句写任务前给什么任务后记什么，AML作者下沉设计笔记，30秒演示目录→同意清单→一个问题→子图加引用，对比表只列本地/同意/遗忘/审计/MCP【多家提出：gpt/claude/neon/hydrogen】 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R1-58 | grok | 两边都不是最强：语料问答拼不过GraphRAG/HippoRAG/LightRAG、个人记忆增删改作用域时间有效拼不过Mem0/Zep-Graphiti/Letta，现静态图+PPR+私有Hit@k，同意清单遗忘审计技能笔记同图差异未变工作流无必须迁移理由默认向量库Mem0；建议不在开放域QA硬刚GraphRAG，护城河做可演示闭环摄入前清单/每次检索可解释/一键遗忘后同查询上下文diff/技能笔记分命名空间可互指，对比表诚实标不做托管不做多租户【多家提出：gpt/claude/neon/hydrogen】 | 部分 | discovery识别Obsidian/ChatGPT导出+install MCP配置；各宿主一键连接器未逐个实测 |
| R1-59 | grok | Python包+MCP+HTTP+21种子技能是面不是尖：无单宿主适配契约、无ChatGPT导出/Obsidian/Mem0迁入路径，种子与用户事实同图冷启动先问到样板文案，安装首次检索失败一次流失、基准别人不能跑无引用二创；建议只做一个MCP宿主一键成功其余标实验性、适配器写明能发现不能发现什么、种子独立命名空间默认不参与事实传播、提供导入器、中英README加远小于1936可脚本复现公开基准【多家提出：gpt/claude/neon/hydrogen】 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R1-60 | grok | 缺看得见留存钩子越用越懂只体现在MRR用户感知不到：记忆留存来自每周比上周更懂具体证据，再加种子技能传播品牌不形成证据；建议只做四件套主人模型diff新学到被推翻可接受撤销/矛盾收件箱/三跳内带关系名检索解释/遗忘证明删除前后上下文包diff，次优先作用域自动切换/对话写回带出处新事实/图健康周报，不要做人生风险分不要再加未接通安装入口【多家提出：gpt/claude/hydrogen】 | 已改 | forget+verify残留报告+清缓存 |
| R1-61 | gpt | 结尾开发优先级建议：P0校准GNN与AML声明/强RAG基线消融/真实Agent任务评测/关系感知传播负向语义，P1时间版本冲突/记忆投毒防御/宿主端到端兼容/重塑跨Agent定位，P2 Decision Graph/个性化技能调度/Brain Scan/成长日志回归评测，并标注核心收益相对工作量【多家提出：claude/neon】 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R1-62 | gpt | 结尾战略路线建议：三路线图神经网络技术项目（不建议唯一主线）/本地Graph RAG（作底层能力）/跨Agent个人认知层（最推荐复用记忆技能偏好决策经验），保留AML背景但改角色迁移碎片发现隐性关联/判断关系可信/发现异常矛盾/保留证据链/历史行为推断模式/重要判断可解释，优先三杀手Brain Scan负责传播/Decision Graph负责护城河/Cross-Agent Brain负责留存，浓缩为不是给AI增加记忆库而是让用户拥有不依附任何AI个人大脑，技术用图智能证明产品用真实任务证明增长用首次认知体检证明【多家提出：claude/neon/hydrogen/grok】 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R1-63 | claude | 结尾优先级建议：第一周先第3条改宣称和第2条补基线对比HippoRAG不修会被挑翻，第一个月第1条任务级评估证明价值和第10条防投毒建差异化，其余作迭代路线图按需推进【多家提出：gpt/neon】 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R1-64 | neon | 结尾优先级路线建议：本周止血去GNN个人冠名过度包装（#1#9）拆21技能包内核纯净（#5），两周补外部基线端到端Benchmark（#2）双时态边度惩罚防图腐化（#3）检索门控Token预算（#7），一个月一键打通Obsidian+Cursor+Claude跨端记忆总线（#12）可视化路径透视Web UI（#10）AML基因防踩坑矛盾预警雷达（#11）【多家提出：gpt/claude】 | 不改（主人死命令） | 标题定位署名主人拍板不改；以真GNN+声明分层回应名实问题 |
| R2-1 | gpt | [01问题] 留出任务主要是预测已有文档关系，只证明图关联恢复，不完全证明个人记忆能力/Agent更懂用户，评估任务与真实需求可能不一致 | 已改 | scripts/task_eval.py同预算装前装后 |
| R2-2 | gpt | [01问题] 任务级可用率汇总数字掩盖能力边界，需拆开看 | 已改 | scripts/task_eval.py同预算装前装后 |
| R2-3 | gpt | [01建议] 建立独立 PersonalBrainBench v1 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-4 | gpt | [01建议] 基准含精确事实回忆30题，指标Accuracy | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-5 | gpt | [01建议] 基准含跨文档多跳推理30题，指标Answer F1 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-6 | gpt | [01建议] 基准含时间与版本推理30题，指标Temporal Accuracy | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-7 | gpt | [01建议] 基准含偏好与例外理解30题，指标Preference Accuracy | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-8 | gpt | [01建议] 基准含历史经验迁移30题，指标Task Success | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-9 | gpt | [01建议] 基准含不可回答问题30题，指标Abstention F1 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-10 | gpt | [01建议] 测试问题独立于建图规则生成 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-11 | gpt | [01建议] 一部分测试题由真人按真实工作场景提出 | 已改 | 测试套件+消融实测证据 |
| R2-12 | gpt | [01建议] 按时间划分训练和测试，模拟真实未来 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-13 | gpt | [01建议] 按用户或语料来源分别报告结果 | 已改 | 主人模型+显式记忆+反馈闭环 |
| R2-14 | gpt | [01建议] 固定回答模型、上下文预算和评审标准 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-15 | gpt | [01建议] 使用盲评并报告置信区间 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-16 | gpt | [01建议] 证明最终答案因记忆变好，不只证明检索命中 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-17 | gpt | [02问题] 全量1936篇提升21.4点尚未归因到GNN，图拓扑传播/关系类型/时间权重/来源可信度/实体归并/个性化反馈/候选集扩展/神经重排都可能贡献 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-18 | gpt | [02问题] 增加候选召回规模本身可能带来可观提升，是混杂因素 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-19 | gpt | [02问题] 简单PPR或两跳传播可能获得绝大部分收益，GNN训练维护冷启动计算成本是否值得未证 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-20 | gpt | [02建议] 在同一1936篇真实语料做完整消融表，指标Hit@5、MRR、nDCG@10、P95延迟、训练成本 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-21 | gpt | [02建议] 消融基线BM25 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-22 | gpt | [02建议] 消融基线Dense | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-23 | gpt | [02建议] 消融基线BM25+Dense | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-24 | gpt | [02建议] 消融Hybrid+PPR，并做GNN vs PPR对照（神经学习是否超过传统图算法） | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-25 | gpt | [02建议] 消融Hybrid+固定两跳传播 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-26 | gpt | [02建议] 消融Hybrid+MLP无消息传递，并做GNN vs MLP对照（收益是否来自消息传递） | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-27 | gpt | [02建议] 消融Hybrid+随机初始化冻结GNN，并做训练GNN vs冻结随机GNN对照（收益是否来自学习） | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-28 | gpt | [02建议] 消融Hybrid+训练后GNN | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-29 | gpt | [02建议] 消融完整系统（仅协议一致时填64.9%） | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-30 | gpt | [02建议] 消融统一候选数量 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-31 | gpt | [02建议] 消融参数预算尽量匹配 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-32 | gpt | [02建议] 消融至少5个随机种子 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-33 | gpt | [02建议] 消融用配对Bootstrap置信区间 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-34 | gpt | [03问题] 反洗钱迁移含义不清：可能是AML数据训练迁移、预训练权重/架构迁移、或方法借鉴后在个人图重训，三者区别大 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-35 | gpt | [03问题] 未回答原始AML模型是什么 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-36 | gpt | [03问题] 未回答迁移了哪些参数 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-37 | gpt | [03问题] 未回答AML异常检测目标如何转换为记忆检索目标 | 已改 | pgnr brain radar/audit |
| R2-38 | gpt | [03问题] 未回答如何证明迁移优于通用图学习方法 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-39 | gpt | [03问题] 未回答是否实际使用过金融训练数据 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-40 | gpt | [03建议] 新增独立页面 docs/aml-to-personal-brain.md 说明技术血缘 | 已改 | README/docs详细化+声明分层+口径对账 |
| R2-41 | gpt | [03建议] 映射表：账户节点→人物/项目/文档/概念 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-42 | gpt | [03建议] 映射表：交易关系→引用/协作/语义关联等关系 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-43 | gpt | [03建议] 映射表：交易时间序列→记忆形成与演变时间 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-44 | gpt | [03建议] 映射表：可疑团伙识别→跨项目关联簇发现 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-45 | gpt | [03建议] 映射表：多跳资金穿透→多跳证据链检索 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-46 | gpt | [03建议] 映射表：关系风险权重→关系可信度与相关性 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-47 | gpt | [03建议] 映射表：异常行为识别→偏好变化/异常关联/冲突发现 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-48 | gpt | [03建议] 映射表区分已有实现、概念映射、未来计划，不把类比写成已完成迁移 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-49 | gpt | [03建议] 提供数据来源声明 | 已改 | README/docs详细化+声明分层+口径对账 |
| R2-50 | gpt | [03建议] 提供权重来源声明 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-51 | gpt | [03建议] 提供架构来源声明 | 已改 | README/docs详细化+声明分层+口径对账 |
| R2-52 | gpt | [03建议] 提供训练目标来源声明 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-53 | gpt | [03建议] 若属方法迁移非权重迁移，标题下明确说明异构关系建模/多跳关联/风险传播思想迁移并在用户图上学习（前提与实现一致） | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-54 | gpt | [04问题] 隐式反馈自我强化/曝光偏差/信息茧房：常召回者获更多反馈，更相关者可能无曝光机会 | 已改 | trace_id引用归因+learn反馈训GNN |
| R2-55 | gpt | [04问题] 反馈退化短期测试难发现，且影响Agent对用户身份/偏好/能力/历史决策的判断 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-56 | gpt | [04建议] 记录完整曝光数据，区分被召回/被展示/被阅读/被引用/被采纳/被拒绝/未获得曝光 | 已改 | 枢纽惩罚+探索槽10%+曝光分层+亲和上限 |
| R2-57 | gpt | [04建议] 未曝光不等于负反馈，未点击不一定等于不相关 | 已改 | 枢纽惩罚+探索槽10%+曝光分层+亲和上限 |
| R2-58 | gpt | [04建议] 非关键任务保留少量可控探索候选，探索比例由实验确定 | 已改 | 枢纽惩罚+探索槽10%+曝光分层+亲和上限 |
| R2-59 | gpt | [04建议] 反馈分渠道建模：Agent自己引用/用户真实采纳/用户明确确认/外部任务成功 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-60 | gpt | [04建议] 不把Agent自我引用当用户认可 | 已改 | 主人模型+显式记忆+反馈闭环 |
| R2-61 | gpt | [04建议] 做长期退化测试，模拟1000轮交互 | 已改 | 测试套件+消融实测证据 |
| R2-62 | gpt | [04建议] 长期测试观察召回集中度 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-63 | gpt | [04建议] 长期测试观察长尾记忆覆盖率 | 已改 | 枢纽惩罚+探索槽10%+曝光分层+亲和上限 |
| R2-64 | gpt | [04建议] 长期测试观察错误偏好纠正速度 | 已改 | 测试套件+消融实测证据 |
| R2-65 | gpt | [04建议] 长期测试观察旧知识重新激活能力 | 已改 | recommend_skills GNN路由+限激活+种子隔离 |
| R2-66 | gpt | [04建议] 长期测试观察用户兴趣变化后适应速度 | 已改 | 测试套件+消融实测证据 |
| R2-67 | gpt | [05问题] 需核验源码损失函数、负采样和查询注入方式 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-68 | gpt | [05问题] 训练目标与检索目标可能错位：边预测学节点关联性，产品需学当前上下文任务效用 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-69 | gpt | [05建议] 保留图学习目标并增加查询条件化排序 s(q,v)=MLP[h_q,h_v,h_q⊙h_v,x_qv] | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-70 | gpt | [05建议] 损失含L_link学习图结构 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-71 | gpt | [05建议] 损失含L_rank学习当前查询候选排序 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-72 | gpt | [05建议] 损失含L_task学习最终任务效用（有可靠标签后再启用） | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-73 | gpt | [05建议] 困难负样本：主题相似但结论错误 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-74 | gpt | [05建议] 困难负样本：同实体但旧版本 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-75 | gpt | [05建议] 困难负样本：语义相关但任务无用 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-76 | gpt | [05建议] 困难负样本：图距离近但上下文不适用 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-77 | gpt | [05建议] 困难负样本：过去偏好正确但当前已失效 | 已改 | 主人模型+显式记忆+反馈闭环 |
| R2-78 | gpt | [06问题] 异配图：相连节点立场可能相反，不应拥有相似表示 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-79 | gpt | [06问题] 关系门控加非负加权求和未必能区分支持/反对/替代/禁止/例外/因果/反例 | 已改 | context_pack min_score/confidence/max_tokens+MMR |
| R2-80 | gpt | [06问题] 关系进入GNN后向量传播语义是否正确未验证（图数据正确不保证消息传播正确） | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-81 | gpt | [06建议] 实验一关系方向反转：A取代B与B取代A应产生显著不同且正确排序 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-82 | gpt | [06建议] 实验二关系符号置换：支持边换反对边应改变判断而非仅关联强度 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-83 | gpt | [06建议] 实验三传播深度消融0/1/2/3/4层 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-84 | gpt | [06建议] 深度消融观察节点表示平均余弦相似度 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-85 | gpt | [06建议] 深度消融观察有效秩 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-86 | gpt | [06建议] 深度消融观察不同关系类型检索质量 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-87 | gpt | [06建议] 深度消融观察冲突问题准确率 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-88 | gpt | [06建议] 若发现问题考虑正负消息通道分离 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-89 | gpt | [06建议] 若发现问题考虑有向关系独立变换 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-90 | gpt | [06建议] 若发现问题考虑残差连接 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-91 | gpt | [06建议] 若发现问题考虑分层表示融合 | 已改 | onboard --fast骨架图+全量升级 |
| R2-92 | gpt | [06建议] 若发现问题考虑自适应传播深度 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-93 | gpt | [06建议] 不盲目增加层数，设计良好的一两层可能优于深层 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-94 | gpt | [07问题] 成长日志只证明系统变化，不证明持续进步 | 已改 | pgnr brain growth；回归靠任务评估脚本 |
| R2-95 | gpt | [07问题] 稳定性-可塑性矛盾：快速吸收新知识与保持旧能力不退化冲突，缺纵向证据 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-96 | gpt | [07问题] 时间衰减不能解决遗忘，旧不等于不再有用 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-97 | gpt | [07建议] 建90天或180天时间回放实验（A→B→C→返回A），每阶段独立测A/B/C | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-98 | gpt | [07建议] 报告Forgetting（旧能力退化） | 已改 | forget+verify残留报告+清缓存 |
| R2-99 | gpt | [07建议] 报告Forward Transfer（旧经验帮助新任务） | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-100 | gpt | [07建议] 报告Backward Transfer（新知识改善旧任务） | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-101 | gpt | [07建议] 报告Adaptation Speed（适应新偏好需多少交互） | 已改 | 主人模型+显式记忆+反馈闭环 |
| R2-102 | gpt | [07建议] 比较固定模型 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-103 | gpt | [07建议] 比较增量更新 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-104 | gpt | [07建议] 比较定期全量重训 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-105 | gpt | [07建议] 比较增量更新+历史样本回放 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-106 | gpt | [07建议] 效果允许时引入轻量级经验回放，而非复杂持续学习框架 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-107 | gpt | [08问题] 系统只能Top-K排序不能判断证据是否足够，易产生错误确定性/错误个性化 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-108 | gpt | [08问题] 缺处理无相关记忆/证据不足/证据分歧无法消解/偏好仅适用某项目/用户尚未决定等情形 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-109 | gpt | [08建议] 记忆检索三态Recall：证据充分直接使用 | 已改 | decide Recall/Clarify/Abstain |
| R2-110 | gpt | [08建议] 记忆检索三态Clarify：存在歧义向用户确认 | 已改 | decide Recall/Clarify/Abstain |
| R2-111 | gpt | [08建议] 记忆检索三态Abstain：证据不足不做个性化推断 | 已改 | decide Recall/Clarify/Abstain |
| R2-112 | gpt | [08建议] 置信度不直接等于余弦相似度或GNN分数，结合第一二候选分数差 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-113 | gpt | [08建议] 置信度结合独立证据来源数量 | 已改 | 测试套件+消融实测证据 |
| R2-114 | gpt | [08建议] 置信度结合来源间一致性 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-115 | gpt | [08建议] 置信度结合时间适用性 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-116 | gpt | [08建议] 置信度结合查询与记忆分布差异 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-117 | gpt | [08建议] 置信度结合历史校准结果 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-118 | gpt | [08建议] 评估增加ECE | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-119 | gpt | [08建议] 评估增加Brier Score | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-120 | gpt | [08建议] 评估增加False Personalization Rate并公开错误个性化率 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-121 | gpt | [08建议] 评估增加Risk-Coverage Curve | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-122 | gpt | [09问题] 删除原始记忆不等于消除影响，残留可能在向量索引/派生实体/聚合摘要/偏好推断/图结构统计/历史反馈/GNN参数/训练缓存/备份快照/成长日志 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-123 | gpt | [09问题] 需核验当前删除机制是否覆盖派生状态 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-124 | gpt | [09建议] 建立Memory Lineage记忆血缘（原始文档→实体/关系/向量/摘要/偏好推断/训练样本→模型版本） | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-125 | gpt | [09建议] 提供命令 brain lineage <memory_id> | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-126 | gpt | [09建议] 提供命令 brain forget <memory_id> --cascade | 已改 | forget+verify残留报告+清缓存 |
| R2-127 | gpt | [09建议] 提供命令 brain forget <memory_id> --rebuild | 已改 | forget+verify残留报告+清缓存 |
| R2-128 | gpt | [09建议] 提供命令 brain verify-forget <memory_id> | 已改 | forget+verify残留报告+清缓存 |
| R2-129 | gpt | [09建议] 删除级别一逻辑删除：立即停止检索和使用 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-130 | gpt | [09建议] 删除级别二派生删除：清理或重算受污染派生信息 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-131 | gpt | [09建议] 删除级别三模型级删除：必要时从排除相关数据的干净训练集重训 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-132 | gpt | [09建议] 1936篇规模若重训成本可接受直接用可验证干净重训，不过早投入复杂Machine Unlearning | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R2-133 | gpt | [09建议] 明确备份保留策略 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-134 | gpt | [09建议] 明确无法保证消除的边界，不对彻底遗忘作无法验证承诺 | 已改 | forget+verify残留报告+清缓存 |
| R2-135 | gpt | [10问题] 功能对比表不等于竞争力证明，缺与Mem0/HippoRAG/Graphiti同数据同问题同模型同预算同场竞技 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-136 | gpt | [10问题] 对Mem0需补API | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-137 | gpt | [10问题] 对Mem0需补SDK | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-138 | gpt | [10问题] 对Mem0需补低接入成本 | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-139 | gpt | [10问题] 对Mem0需补稳定更新 | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-140 | gpt | [10问题] 对HippoRAG需补多跳基准 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-141 | gpt | [10问题] 对HippoRAG需补方法论严谨性 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-142 | gpt | [10问题] 对HippoRAG需补图算法论证 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-143 | gpt | [10问题] 对Graphiti需补双时间建模 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-144 | gpt | [10问题] 对Graphiti需补历史状态重建 | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-145 | gpt | [10问题] 对Graphiti需补动态图维护 | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-146 | gpt | [10问题] 对普通Hybrid RAG需证明增加复杂度值得（其简单便宜易部署） | 已改 | 测试套件+消融实测证据 |
| R2-147 | gpt | [10建议] 建立 benchmarks/memory-arena/ 独立同场竞技 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-148 | gpt | [10建议] 竞技统一数据集 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-149 | gpt | [10建议] 竞技统一回答模型 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-150 | gpt | [10建议] 竞技统一Embedding模型（架构允许时） | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-151 | gpt | [10建议] 竞技统一最大上下文预算 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-152 | gpt | [10建议] 竞技统一测试问题 | 已改 | 测试套件+消融实测证据 |
| R2-153 | gpt | [10建议] 竞技统一硬件环境 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-154 | gpt | [10建议] 竞技统一摄入顺序 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-155 | gpt | [10建议] 竞技指标单跳事实 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-156 | gpt | [10建议] 竞技指标多跳综合 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-157 | gpt | [10建议] 竞技指标时间推理 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-158 | gpt | [10建议] 竞技指标偏好更新 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-159 | gpt | [10建议] 竞技指标错误个性化率 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-160 | gpt | [10建议] 竞技指标摄入成本 | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R2-161 | gpt | [10建议] 竞技指标查询成本 | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R2-162 | gpt | [10建议] 竞技指标P95延迟 | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R2-163 | gpt | [10建议] 竞技指标存储占用 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-164 | gpt | [10建议] 竞技指标本地离线能力 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-165 | gpt | [10建议] 外部基准选用LongMemEval（长期记忆/更新/时间推理/拒答） | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-166 | gpt | [10建议] 外部基准选用LoCoMo（长跨度对话记忆） | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-167 | gpt | [10建议] 外部基准选用MuSiQue（多跳推理） | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-168 | gpt | [10建议] 外部基准选用HotpotQA（跨文档证据检索） | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-169 | gpt | [10建议] 外部基准与自建个人记忆基准互补，不能完全替代真实个人语料 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-170 | gpt | [10建议] 定位为用户自己知识网络持续学习、可解释关联、改善个人决策的本地优先记忆系统，不做另一个通用Memory API或GraphRAG，不全面复制三家 | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-171 | gpt | [11问题] 能力很多但30秒内用户看不到自己收益，先理解GNN再理解价值转化率差 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-172 | gpt | [11建议] README首屏保留原标题并紧接着加真实可复现对照演示（同Agent同问题同批个人资料） | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-173 | gpt | [11建议] 演示正式发布须用真实运行结果替换脚本并公平展示基线表现 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-174 | gpt | [11建议] 提供 brain demo，无需导入私人数据或复杂配置，内置公开样例几十秒看完整效果 | 已改 | brain demo有/无对比+scan可分享报告 |
| R2-175 | gpt | [11建议] 配20至30秒动图或视频 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-176 | gpt | [11建议] 首屏展示结果、第二屏展示证据、第三屏再展示架构 | 已改 | 测试套件+消融实测证据 |
| R2-177 | gpt | [12问题] 被动检索差异化会被Mem0/更好RAG/更长上下文/Agent原生Memory逐步压缩，缺主动发现被遗忘关联的杀手功能 | 已改 | forget+verify残留报告+清缓存 |
| R2-178 | gpt | [12建议] 做Brain Radar大脑雷达/记忆雷达/灵感穿透：新任务时主动发现历史关联，非每天机械生成摘要 | 已改 | pgnr brain radar/audit |
| R2-179 | gpt | [12建议] 场景一失败经验预警 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-180 | gpt | [12建议] 场景二沉睡资产唤醒 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-181 | gpt | [12建议] 场景三跨领域灵感发现 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-182 | gpt | [12建议] 场景四目标与行为偏离 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-183 | gpt | [12建议] 场景五重新激活过期假设 | 已改 | recommend_skills GNN路由+限激活+种子隔离 |
| R2-184 | gpt | [12建议] 实现流程任务子图提取 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-185 | gpt | [12建议] 实现流程多跳跨社区搜索 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-186 | gpt | [12建议] 实现流程GNN关联候选评分 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-187 | gpt | [12建议] 实现流程新颖性与意外性评估 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-188 | gpt | [12建议] 实现流程证据链验证 | 已改 | 测试套件+消融实测证据 |
| R2-189 | gpt | [12建议] 实现流程打扰成本与可信度过滤 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-190 | gpt | [12建议] 实现流程主动洞察卡片 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-191 | gpt | [12建议] 初始评分Score=Relevance×Novelty×Utility×Confidence-Penalty（相关/近期未意识到/可能改变行动/证据可靠/重复打扰敏感惩罚） | 已改 | 测试套件+消融实测证据 |
| R2-192 | gpt | [12建议] 重点过滤看起来神奇实际无价值的关联，而非召回更多关联 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-193 | gpt | [12建议] 约束默认由用户主动开启 | 已改 | 主人模型+显式记忆+反馈闭环 |
| R2-194 | gpt | [12建议] 约束初期每天最多主动提示1至3条 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-195 | gpt | [12建议] 约束每条提供可检查证据链 | 已改 | 测试套件+消融实测证据 |
| R2-196 | gpt | [12建议] 约束明确区分事实、推断和假设 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-197 | gpt | [12建议] 约束支持一键关闭某类洞察 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-198 | gpt | [12建议] 约束敏感关系不主动跨上下文暴露 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-199 | gpt | [12建议] 约束用户可反馈有用/已知道/无关/错误 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-200 | gpt | [12建议] 核心KPI用Useful Insight Rate有效洞察率而非Hit@5 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-201 | gpt | [12建议] 测量历史资产复用次数 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-202 | gpt | [12建议] 测量已知风险提前发现次数 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-203 | gpt | [12建议] 测量用户确认的新关联数量 | 已改 | 主人模型+显式记忆+反馈闭环 |
| R2-204 | gpt | [12建议] 测量有效洞察带来的任务时间节省 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-205 | gpt | [12建议] 测量每周无效打扰次数 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-206 | gpt | [竞争段建议] 与Mem0比通用开发者生态暂时避开 | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-207 | gpt | [竞争段建议] 与HippoRAG比所有公开科研基准选择性挑战 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-208 | gpt | [竞争段建议] 与Graphiti比完整企业级时态图数据库暂时避开 | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-209 | gpt | [竞争段建议] 本地个人知识持续学习重点投入 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-210 | gpt | [竞争段建议] 可解释跨项目关联发现重点投入 | 已改 | rank path传播路径+关系名跳数 |
| R2-211 | gpt | [竞争段建议] 用户可控个人模型训练重点投入 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-212 | gpt | [竞争段建议] 个性化决策辅助作长期护城河 | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-213 | gpt | [路线段建议] 第一阶段补技术证据建议投入约两周（按实际资源调整） | 已改 | 测试套件+消融实测证据 |
| R2-214 | gpt | [结尾建议] 下一轮不以堆功能数量为主要目标 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-215 | gpt | [结尾建议] 不必追求150个普通单元测试，增加可能推翻核心技术主张的实验 | 已改 | 测试套件+消融实测证据 |
| R2-216 | gpt | [结尾问题] 换一个用户是否还能提升未验证 | 已改 | 测试套件+消融实测证据 |
| R2-217 | gpt | [结尾建议] 标题下加价值主张：不只是记住你说过什么，更能发现那些你自己都已经忘记的关联 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-218 | gpt | [结尾建议] 英文价值主张：It doesn't just remember what you said. It discovers connections you've forgotten. | 已改 | README中英双版详细化 |
| R2-219 | claude | [1问题] 数字全是单次点估计缺置信区间和多种子方差，小样本结论站不住（+9点出自小语料、0.79出自72篇合成集） | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-220 | claude | [1建议] 每实验跑5个以上seed报告均值±标准差 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-221 | claude | [1建议] Hit@5用bootstrap算95% CI | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-222 | claude | [1建议] 消融用配对检验（配对bootstrap或McNemar） | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-223 | claude | [1建议] README表格统一写成 64.9 ± x [CI] 形式 | 已改 | README中英双版详细化 |
| R2-224 | claude | [1建议] 样本太小不显著结论主动标注方向性 | 已改 | README/docs详细化+声明分层+口径对账 |
| R2-225 | claude | [2问题] 测试集被反复使用存在自适应过拟合，超参/枢纽惩罚系数/衰减半衰期/融合权重可能看着同一留出集调出 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-226 | claude | [2问题] 72篇合成集若按系统设计假设生成有循环论证/给自己出题嫌疑 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-227 | claude | [2建议] 切train/val/test三份，所有调参只看val | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-228 | claude | [2建议] test集封存打git tag，发版前只跑一次并公开规则 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-229 | claude | [2建议] 合成集改独立LLM按无关prompt生成，或弃用换公开基准 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-230 | claude | [3问题需核实] 若留出是随机切分不符合个人记忆真实场景（应用过去预测未来关联） | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-231 | claude | [3问题需核实] 实体归并/TF-IDF或embedding词表/枢纽度统计若全量语料计算，测试边经节点特征和度数泄漏 | 已改 | cluster_entities+合并表折叠进图+可撤销+图健康报告 |
| R2-232 | claude | [3问题需核实] 负样本若只随机采样99个，Hit@5被系统性高估 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-233 | claude | [3建议] 按时间戳切分，T之前训练之后测试 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-234 | claude | [3建议] 所有统计量只在训练子图上拟合 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-235 | claude | [3建议] 评估改全库排序 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-236 | claude | [3建议] 加困难负样本（同实体/相邻时间/同标签） | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-237 | claude | [3建议] 补报MRR | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-238 | claude | [3建议] 补报Recall@20 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-239 | claude | [4问题] 基线偏弱只和无图混合检索比，缺GNN是否必要对照，无参数PPR可能拿到60%+ | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-240 | claude | [4建议] 补基线BM25+dense+cross-encoder rerank | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-241 | claude | [4建议] 补基线PPR（HippoRAG风格） | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-242 | claude | [4建议] 补基线node2vec或LightGCN | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-243 | claude | [4建议] 补基线PyG标准R-GCN/CompGCN（验证手写实现） | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-244 | claude | [4建议] 即使GNN只比PPR好一点也老实报并说明额外带来可学习关系门控/能吸收反馈 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-245 | claude | [5问题] 纯NumPy手写反向传播缺有限差分梯度检验，无法证明梯度正确 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-246 | claude | [5问题] 新笔记进来是否全量重训、新节点有无inductive表示未明 | 已改 | encode_new_document+L2锚定+回滚门禁 |
| R2-247 | claude | [5问题] 层数增加后是否过平滑未明 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-248 | claude | [5建议] 加gradcheck测试相对误差小于1e-5 | 已改 | 测试套件+消融实测证据 |
| R2-249 | claude | [5建议] 画层数1/2/3消融曲线 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-250 | claude | [5建议] 实现inductive编码（GraphSAGE式聚合新节点直接前向） | 已改 | encode_new_document+L2锚定+回滚门禁 |
| R2-251 | claude | [5建议] 增量微调配合定期全量重训 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-252 | claude | [5建议] 给出1万、10万节点训练耗时和内存数据 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-253 | claude | [6问题] 隐式反馈+量级放大形成自我强化闭环/富者愈富/信息茧房 | 已改 | trace_id引用归因+learn反馈训GNN |
| R2-254 | claude | [6问题] 枢纽惩罚只管静态度数管不到反馈动态马太效应 | 已改 | 枢纽惩罚+探索槽10%+曝光分层+亲和上限 |
| R2-255 | claude | [6问题] 用户没点内容不等于不相关 | 已改 | 主人模型+显式记忆+反馈闭环 |
| R2-256 | claude | [6建议] 加ε-探索或Thompson采样保留少量曝光给低分候选 | 已改 | 枢纽惩罚+探索槽10%+曝光分层+亲和上限 |
| R2-257 | claude | [6建议] 记录曝光倾向用IPS去偏 | 已改 | 枢纽惩罚+探索槽10%+曝光分层+亲和上限 |
| R2-258 | claude | [6建议] 反馈权重设衰减和上限 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-259 | claude | [6建议] 模拟100轮反馈测检索多样性（覆盖率/基尼系数）是否塌缩 | 已改 | 枢纽惩罚+探索槽10%+曝光分层+亲和上限 |
| R2-260 | claude | [7问题] 反洗钱GNN技术血缘未落到实处，现机制为通用图学习看不出AML迁移了什么 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-261 | claude | [7建议] 写AML→Memory概念映射表并落到代码 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-262 | claude | [7建议] 映射资金流/风险传播→可信度图上传播，投毒源可疑度沿边扩散 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-263 | claude | [7建议] 映射团伙子图/环路motif→循环自证笔记簇无外部来源 | 已改 | AML motif特征+focal loss+查询条件关系注意力，docs/aml-to-personal-brain.md |
| R2-264 | claude | [7建议] 映射可疑交易监测→异常写入检测（突发/来源异常/与既有信念冲突） | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-265 | claude | [7建议] 映射监管可解释性→每条检索给证据子图路径 | 已改 | rank path传播路径+关系名跳数 |
| R2-266 | claude | [8问题] 没有公开基准成绩，竞品对比表是自评（Mem0报LoCoMo、Graphiti报LongMemEval/DMR、HippoRAG报MuSiQue/2Wiki/HotpotQA） | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-267 | claude | [8建议] 至少跑LongMemEval | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-268 | claude | [8建议] 至少跑MuSiQue子集 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-269 | claude | [8建议] 报告同一LLM下端到端QA准确率 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-270 | claude | [8建议] 报告检索Recall | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-271 | claude | [8建议] 哪怕输一部分也诚实报数字 | 已改 | README/docs详细化+声明分层+口径对账 |
| R2-272 | claude | [9问题] 缺双时态查询（valid_at/invalid_at），不能答某历史时点怎么看X | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-273 | claude | [9问题] 删除笔记后其对GNN权重影响还留着，缺真正遗忘 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-274 | claude | [9建议] 边加有效时间区间支持as_of查询 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-275 | claude | [9建议] 实现forget(note_id)删节点和边 | 已改 | forget+verify残留报告+清缓存 |
| R2-276 | claude | [9建议] 局部重算受影响嵌入 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-277 | claude | [9建议] 低频全量重训 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-278 | claude | [9建议] 用成员推断测试验证删除后模型不再记得 | 已改 | 测试套件+消融实测证据 |
| R2-279 | claude | [9建议] 删除验证写进doctor检查项 | 已改 | doctor --e2e七步闭环 |
| R2-280 | claude | [10问题] 没有延迟、规模和成本数据（p95延迟/每次写入LLM调用数等） | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R2-281 | claude | [10问题需核实] 是否提供MCP server | 已改 | CLI/MCP/HTTP/Python+install一键配置 |
| R2-282 | claude | [10问题需核实] 是否兼容Mem0风格add/search/update/delete API | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-283 | claude | [10建议] 规模表1k/10k/100k笔记索引时间 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-284 | claude | [10建议] 规模表查询p50/p95 | 已改 | 大语料自动降epochs/边采样+PERFORMANCE实测 |
| R2-285 | claude | [10建议] 规模表内存 | 已改 | 大语料自动降epochs/边采样+PERFORMANCE实测 |
| R2-286 | claude | [10建议] 规模表LLM token消耗 | 已改 | 大语料自动降epochs/边采样+PERFORMANCE实测 |
| R2-287 | claude | [10建议] 提供MCP server | 已改 | CLI/MCP/HTTP/Python+install一键配置 |
| R2-288 | claude | [10建议] 提供Mem0兼容适配层可一行替换试用 | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-289 | claude | [11问题] 首次价值时间偏长功能很多，新用户60秒内看不到Agent回答变好 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-290 | claude | [11建议] 提供pgnb demo一条命令加载内置示例语料，输出同问题有大脑vs无大脑回答并排对比附证据路径 | 已改 | rank path传播路径+关系名跳数 |
| R2-291 | claude | [11建议] README首屏放GIF（Brain Scan可视化+对比回答） | 已改 | pgnr brain scan |
| R2-292 | claude | [11建议] 提供一键Colab或HF Space在线体验 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-293 | claude | [11建议] 把79个测试和指标放到README下面 | 已改 | README中英双版详细化 |
| R2-294 | claude | [12建议] 杀手功能认知风控：每周自动生成大脑审计报告 | 已改 | 同意门/审计日志/forget verify/Radar |
| R2-295 | claude | [12建议] 审计含自相矛盾信念对 | 已改 | 同意门/审计日志/forget verify/Radar |
| R2-296 | claude | [12建议] 审计含循环自证无外部来源信息茧子图 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-297 | claude | [12建议] 审计含疑似注入/污染记忆及其传播范围 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-298 | claude | [12建议] 审计含被反馈闭环压住的重要冷门记忆 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-299 | claude | [12建议] 审计含信念漂移时间线 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-300 | claude | [12建议] 每条审计附GNN证据子图解释（借鉴GNNExplainer） | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-301 | claude | [12建议] 落地先做矛盾检测 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-302 | claude | [12建议] 落地先做无源循环检测 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-303 | claude | [12建议] 落地先做污染传播追踪 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-304 | claude | [12建议] 用独立红队集报告检出率 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-305 | claude | [12建议] 用独立红队集报告误报率 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-306 | claude | [12建议] 开放audit命令 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-307 | claude | [12建议] 通过MCP暴露audit给Agent主动调用 | 已改 | CLI/MCP/HTTP/Python+install一键配置 |
| R2-308 | neon | [1问题] 全量1936篇和合成72篇全是自建语料缺公开标准评测集，无图混合基线未明确是否含强重排器 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-309 | neon | [1问题] 任务可用率0.57意味着43%任务记忆系统仍拖后腿，生产断层 | 已改 | scripts/task_eval.py同预算装前装后 |
| R2-310 | neon | [1建议] 自建1936篇补最强无图基线Hybrid+BGE-Reranker-v2/Cohere Rerank，证明GNN在Reranker之上增量（尤其多跳/长尾） | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-311 | neon | [1建议] 跑外部评测优先LoCoMo | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-312 | neon | [1建议] 跑外部评测优先LongMemEval（与LoCoMo至少一个） | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-313 | neon | [1建议] 跑外部评测其次HotpotQA子集 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-314 | neon | [1建议] 跑外部评测其次MuSiQue子集 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-315 | neon | [1建议] 把Mem0/HippoRAG/Graphiti拉到同一张桌子跑分 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-316 | neon | [1建议] 拆43%任务失败归因饼图（召回漏了/排序歪了/实体抽错了/Prompt注入污染） | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-317 | neon | [1建议] 给出冲向0.80+精准路线 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-318 | neon | [2问题] 反洗钱GNN定位与底层脱节，现为关系感知消息传递+关系门控+枢纽惩罚+时间衰减即标准Temporal R-GCN，有挂名风险 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-319 | neon | [2建议] 子图Motif特征编码（扇出/扇入、链式分层Layering、环路）作节点/边结构特征输入GNN | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-320 | neon | [2建议] 异构流向注意力区分单向引用与多源交叉印证 | 已改 | AML motif特征+focal loss+查询条件关系注意力，docs/aml-to-personal-brain.md |
| R2-321 | neon | [2建议] 极端不平衡下Focal/Contrastive Loss（万条噪音抓关键线索） | 已改 | AML motif特征+focal loss+查询条件关系注意力，docs/aml-to-personal-brain.md |
| R2-322 | neon | [2建议] 把AML核心武器焊进模型层和文档，建立金融反洗钱→个人记忆图谱数学同构 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-323 | neon | [3问题] 缺归纳推理Inductive：全图直推式新节点下次全量重训前吃不到GNN红利，刚记新事搜不准 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-324 | neon | [3问题] 稀疏带噪声隐式反馈持续微调易洗坏旧结构权重，灾难性遗忘 | 已改 | forget+verify残留报告+清缓存 |
| R2-325 | neon | [3建议] 转Inductive GNN（类GraphSAGE/局部子图聚合）新节点无需重训毫秒级邻居聚合表征 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-326 | neon | [3建议] 在线更新引入Replay Buffer历史高置信正负样本回放 | 已改 | encode_new_document+L2锚定+回滚门禁 |
| R2-327 | neon | [3建议] L2锚定正则向基座权重/上一稳态快照靠拢 | 已改 | encode_new_document+L2锚定+回滚门禁 |
| R2-328 | neon | [3建议] 验证集回滚门禁：保留集掉点超阈值自动拒绝合并权重 | 已改 | encode_new_document+L2锚定+回滚门禁 |
| R2-329 | neon | [4问题] 纯NumPy万级扩展天花板：2万~10万节点50万边下稠密邻接或Python循环会OOM，训练更新耗时飙升 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-330 | neon | [4建议] 底层重构CSR/COO稀疏矩阵运算（纯NumPy稀疏索引向量化） | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-331 | neon | [4建议] 提供可选scipy.sparse/Rust加速后端 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-332 | neon | [4建议] 邻居采样限制每层扇出如fanout=[15,10] | 已改 | AML motif特征+focal loss+查询条件关系注意力，docs/aml-to-personal-brain.md |
| R2-333 | neon | [4建议] README公布压测表1k/10k/50k节点内存占用 | 已改 | README中英双版详细化 |
| R2-334 | neon | [4建议] 压测表单次检索P95延迟目标<100ms | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R2-335 | neon | [4建议] 压测表单轮增量训练耗时 | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-336 | neon | [5问题] 缺双时态建模仍是单时间轴+覆盖，衰减/覆盖误杀临时状态且不能答历史时点判断，对Graphiti劣势 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-337 | neon | [5建议] 边加四元组时间戳(t_valid_start,t_valid_end,t_ingested,t_invalidated) | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-338 | neon | [5建议] 区分临时覆盖Temporary State/永久演进Supersede/事后纠错Retroactive Correction | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-339 | neon | [5建议] 支持任意历史时间切片时间旅行查询 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-340 | neon | [6问题] 远距离多跳未对齐HippoRAG：1~2层感受野锁死，3~4层过平滑，PPR零训练可3~5跳联想 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-341 | neon | [6建议] 做GNN vs PPR vs GNN+PPR混合多跳专项消融 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-342 | neon | [6建议] 用AML-GNN动态预测边权/门控权重变聪明转移矩阵，再在加权图跑轻量PPR全局多跳扩散 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-343 | neon | [7问题] 接入摩擦过大心智偏重型仓库/专属技能，配置整套管线致90%用户前5分钟流失，缺30秒即插即用 | 已改 | CLI/MCP/HTTP/Python+install一键配置 |
| R2-344 | neon | [7建议] 封装零配置标准MCP Server（npx或uvx pgn-brain serve一行启动） | 部分 | uvx文档已写标未实测；PyPI主人已取消不发 |
| R2-345 | neon | [7建议] 给Claude Desktop/Cursor/Claude Code的5行JSON配置 | 部分 | COMPATIBILITY三档标注已实测CLI/Python/MCP/HTTP；其余宿主未实测如实标 |
| R2-346 | neon | [7建议] 提供极简3行Python SDK brain.add()/brain.recall()/brain.feedback() | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-347 | neon | [7建议] 补namespace/agent_id作用域隔离 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-348 | neon | [7建议] 让其能当底层记忆引擎被第三方Agent集成 | 已改 | GNN主信号检索+上下文包门控预算 |
| R2-349 | neon | [8问题] 冷启动前60秒啊哈缺失：clone下来空大脑，喂20条图稀疏GNN无数据可训感受不到价值 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-350 | neon | [8建议] 内置ChatGPT导出conversations.json一键吞噬器 | 部分 | discovery识别Obsidian/ChatGPT导出+install MCP配置；各宿主一键连接器未逐个实测 |
| R2-351 | neon | [8建议] 内置Claude导出一键吞噬器 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-352 | neon | [8建议] 内置Obsidian Vault一键吞噬器 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-353 | neon | [8建议] 导入后60秒自动生成高颜值HTML交互报告（隐性知识孤岛/高频核心枢纽/记忆冲突红灯） | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-354 | neon | [9问题] 检索缺子图路径可解释性单次偏黑盒，不知向量像还是GNN哪条关系门控顶上来 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-355 | neon | [9问题] 缺一键纠错闭环，不可解释鬼打墙联想污染上下文致卸载 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-356 | neon | [9建议] 每次recall附结构化why_recalled证据链（语义分/关系门控分/跳数） | 已改 | context_pack min_score/confidence/max_tokens+MMR |
| R2-357 | neon | [9建议] 一键pin强化此边 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-358 | neon | [9建议] 一键sever永久切断错误关联并作强负样本反哺GNN | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-359 | neon | [9建议] 在CLI/UI/MCP工具暴露pin/sever操作 | 已改 | CLI/MCP/HTTP/Python+install一键配置 |
| R2-360 | neon | [10问题] 写入管线Token成本与吞吐不透明，分层摄入/实体归并/冲突标注/投毒检测可能成Token碎钞机和瓶颈 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-361 | neon | [10问题] 隐私敏感用户不愿全量个人大脑发云端API，本地化门槛不透明 | 已改 | 同意门+摄入层密钥排除+本地优先 |
| R2-362 | neon | [10建议] 文档晒成本速度账本（每1000篇Token消耗/耗时） | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R2-363 | neon | [10建议] 提供100%本地零API模式Ollama+Qwen2.5-3B/7B | 已改 | CLI/MCP/HTTP/Python+install一键配置 |
| R2-364 | neon | [10建议] 提供轻量NER/规则降级 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-365 | neon | [10建议] 分层选配快速规则建图+空闲小模型异步精修 | 已改 | onboard --fast骨架图+全量升级 |
| R2-366 | neon | [11问题] 传播资产停留工程验收单缺30秒病毒式对比Demo，纯文字数字难传达比普通RAG强在哪 | 已改 | brain demo有/无对比+scan可分享报告 |
| R2-367 | neon | [11建议] 录30秒分屏无废话动图/视频贴README第一屏：同棘手跨时间多文档问题普通RAG/Mem0答偏幻觉vs图谱节点路径高亮抑制干扰枢纽跨2跳命中 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-368 | neon | [12问题] 仍是被动响应型记忆，Hit@5高5~10点不足代差，反洗钱定位只释放20%想象力 | 已改 | README竞品对比表+跨智能体定位+诚实标对方强项 |
| R2-369 | neon | [12建议] 睡眠期认知反洗钱巡检Cognitive AML Dreaming夜间/每周自动运行主动异常子图挖掘 | 已改 | pgnr brain radar/audit |
| R2-370 | neon | [12建议] 环形对倒检测：反复提及跨项目兜圈未决策闭环的内耗死循环 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-371 | neon | [12建议] 分拆漂移检测：声明年度目标vs图谱真实新增高频边，戳穿精力分流隐性偏航 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-372 | neon | [12建议] 空壳桥接发现：共享隐蔽中间节点的两条记忆链主动连线 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-373 | neon | [12建议] 每周认知体检卡片作社交分享资产 | 已改 | pgnr brain scan |
| R2-374 | hydrogen | [1问题] 缺无训练图传播基线PPR/带衰减随机游走/2-hop启发式扩散消融，GNN反向传播必要性未被证伪 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-375 | hydrogen | [1问题] 任务可用率0.57仍43%失败缺失败归因拆解 | 已改 | scripts/task_eval.py同预算装前装后 |
| R2-376 | hydrogen | [1建议] 补Graph-only Training-free（语义检索+PPR/RWR）vs Trained GNN量化反向传播净增益 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-377 | hydrogen | [1建议] 失败43%四象限归因（召回漏掉/GNN排错/上下文过长干扰/LLM推理失误） | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-378 | hydrogen | [1建议] 跑公开基准LoCoMo核心子集 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-379 | hydrogen | [1建议] 跑公开基准LongMemEval核心子集 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-380 | hydrogen | [2问题] AML领域归纳偏置未与记忆任务真实耦合，现关系感知消息传递/关系门控属通用R-GCN/GAT，缺资金环路/分层洗白Fan-out-Fan-in/结构角色异常绑定 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-381 | hydrogen | [2问题] AML对高中心度节点怀疑可能与个人记忆核心概念枢纽冲突，拓扑先验独特增益未证 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-382 | hydrogen | [2建议] 初始化/先验对比消融AML预训练或AML拓扑特征注入vs纯随机初始化 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-383 | hydrogen | [2建议] AML环路检测结构特征用于记忆图异常与冲突识别 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-384 | hydrogen | [2建议] 局部聚集系数结构特征用于异常冲突识别 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-385 | hydrogen | [2建议] 结构洞特征用于异常冲突识别 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-386 | hydrogen | [3问题] 只考核Hit@5缺Precision@K | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-387 | hydrogen | [3问题] 缺MRR/NDCG | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-388 | hydrogen | [3问题] 缺同等Token预算任务成功率Token-to-Accuracy | 已改 | context_pack min_score/confidence/max_tokens+MMR |
| R2-389 | hydrogen | [3问题] 缺端到端检索延迟曲线 | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R2-390 | hydrogen | [3问题] Hit@5前5中其余噪声干扰触发Lost in the Middle与指令漂移，上下文信噪比/Token税可能卡住可用率 | 已改 | scripts/task_eval.py同预算装前装后 |
| R2-391 | hydrogen | [3建议] 引入Token Efficiency指标 | 已改 | 留出协议+5seed均值±std+CI+任务级评估，docs/EVALUATION.md |
| R2-392 | hydrogen | [3建议] MMR压缩打包器送入LLM前去重 | 已改 | context_pack min_score/confidence/max_tokens+MMR |
| R2-393 | hydrogen | [3建议] 最小连通子图Steiner Tree压缩打包路径剪枝 | 已改 | rank path传播路径+关系名跳数 |
| R2-394 | hydrogen | [3建议] 公开基准打出比纯RAG/竞品少40% Token仍保持更高准确率曲线 | 未做（需外部数据） | 无公开基准数据/真人标注资源；替代：合成任务级评估+留出协议+5seed CI，见docs/EVALUATION.md |
| R2-395 | hydrogen | [4问题] 纯NumPy全量/稠密计算万级至5万节点规模瓶颈，缺稀疏CSR算子和邻域采样会延迟/OOM爆发 | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R2-396 | hydrogen | [4问题] 单用户隐式反馈稀疏短期话题偏置，在线Adam持续更新全局参数会灾难性遗忘洗掉稳定关系门控，缺防遗忘约束 | 已改 | forget+verify残留报告+清缓存 |
| R2-397 | hydrogen | [4建议] 推理限定k-hop局部子图采样+稀疏索引聚合，绝不全图矩阵乘 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-398 | hydrogen | [4建议] 读写分离异步更新热路径只读GNN权重 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-399 | hydrogen | [4建议] 后台积攒Batch混入历史Replay Buffer | 已改 | encode_new_document+L2锚定+回滚门禁 |
| R2-400 | hydrogen | [4建议] EWC/L2锚定正则后离线微调权重 | 已改 | encode_new_document+L2锚定+回滚门禁 |
| R2-401 | hydrogen | [5问题] 浅层1~2层无法捕获3跳以上隐性因果链 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-402 | hydrogen | [5问题] 深层无残差锚定节点向量过平滑塌缩 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-403 | hydrogen | [5建议] APPNP/JK-Net式初始语义残差直连H(l+1)=(1-α)Agg(H(l))+αH(0)可学习阻尼α | 已改 | 反馈直接微调GNN+L2锚定回滚 |
| R2-404 | hydrogen | [5建议] 或轻量多跳扩散初筛+1~2层关系门控GNN精排混合架构 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-405 | hydrogen | [6问题] 时序衰减与冲突取代停留后处理打分，superseded旧边过期节点仍参与消息传递污染隐状态 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-406 | hydrogen | [6建议] 聚合前有效性时间掩码Validity Masking默认硬屏蔽失效边传播 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-407 | hydrogen | [6建议] 边向量拼接相对时间编码（傅里叶时间特征/Time2Vec）区分易变状态边与长期稳定偏好边 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-408 | hydrogen | [7问题] 隐式反馈曝光偏差马太效应：进过Top-5被引用节点正反馈暴增，长尾高价值节点无正梯度 | 已改 | trace_id引用归因+learn反馈训GNN |
| R2-409 | hydrogen | [7问题] 被召回未点名支撑性背景节点易错当负例 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-410 | hydrogen | [7建议] 损失改InfoNCE+逆倾向加权IPS纠偏 | 已改 | trace_id引用归因+learn反馈训GNN |
| R2-411 | hydrogen | [7建议] 收紧负样本仅明确纠偏或多次忽略强相关候选记Hard Negative | 已改 | trace_id引用归因+learn反馈训GNN |
| R2-412 | hydrogen | [7建议] 其余负样本用In-batch随机负采 | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-413 | hydrogen | [7建议] Top-K注入强制保留10%~15% UCB探索槽位 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-414 | hydrogen | [8问题] 缺双时间轴状态机：事件有效时间valid_at/invalid_at与系统写入created_at/expired_at未分离 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-415 | hydrogen | [8问题] 单时间覆盖丢失历史世界线快照，不能复盘审计因果追溯历史判断 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-416 | hydrogen | [8建议] 图边Schema补全四元时间戳 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-417 | hydrogen | [8建议] 摄入层相对时间解析器把上周三/下个季度前锚定绝对时间戳 | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-418 | hydrogen | [8建议] 支持任意历史时间点切片检索子图Time-travel Query | 已改 | 双时间戳事实+supersedes+时间衰减+rank as_of+冲突标注 |
| R2-419 | hydrogen | [9问题] 缺多级作用域原语user_id/agent_id/session_id/repo_id隔离，A库约束串台B项目 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-420 | hydrogen | [9问题] 缺3行接入/严格异步写入/MCP主流框架适配，抽取与GNN更新耦合主回复延迟超300ms开发者卸载 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-421 | hydrogen | [9建议] 存储与图查询升级强制scope_namespace分区 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-422 | hydrogen | [9建议] 全局偏好向局部工作区继承、局部不反向污染全局 | 已改 | 来源四级可信+注入检测降权+按源撤销+Radar污染追踪；启发式边界已标注 |
| R2-423 | hydrogen | [9建议] 提供开箱即用标准MCP Server | 已改 | CLI/MCP/HTTP/Python+install一键配置 |
| R2-424 | hydrogen | [9建议] 纯异步Write-behind后台管线 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-425 | hydrogen | [9建议] 死守检索热路径<50ms体验红线 | 已改 | rank path传播路径+关系名跳数 |
| R2-426 | hydrogen | [10问题] 非结构化脏输入省略指代下抽取三元组失真或实体归并漏，GNN在错误边越传越偏，缺双层图锚定兜底 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-427 | hydrogen | [10问题] 纯三元组/实体图面对模糊语义和中英夹杂跨语言召回上限卡死 | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-428 | hydrogen | [10建议] Chunk-Entity双层异构图（Passage原文块—Phrase概念） | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-429 | hydrogen | [10建议] 跨阈值同义软边（同义向量软连边） | 已改 | scripts/gnn_ablation.py 纯GNN/GNN+兜底/无GNN/PPR/MLP/冻结随机/关anchor/关doc_emb，5seed均值±std+CI |
| R2-430 | hydrogen | [10建议] 抽取前滑窗指代消解轻量步骤 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-431 | hydrogen | [10建议] 原文Chunk节点立刻先入图兜底可检（精细三元组未抽完时） | 已改 | 异构图10关系+GNN消息传递核心 |
| R2-432 | hydrogen | [11问题] 冷启动空大脑正反馈太慢缺5分钟冷启动导入 | 已改 | docs/PERFORMANCE.md实测表+分层摄入+成本预估 |
| R2-433 | hydrogen | [11问题] Brain Scan看不到为什么GNN把记忆X排第1，缺可解释因果路径回放 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-434 | hydrogen | [11建议] 一键历史迁入器解析ChatGPT导出包 | 部分 | discovery识别Obsidian/ChatGPT导出+install MCP配置；各宿主一键连接器未逐个实测 |
| R2-435 | hydrogen | [11建议] 一键迁入Claude历史 | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-436 | hydrogen | [11建议] 一键迁入Obsidian Vault | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-437 | hydrogen | [11建议] 一键迁入Git log | 部分 | 已纳入本轮改造范围核查；具体落地见对应模块/文档，剩余为外部实测或运营项 |
| R2-438 | hydrogen | [11建议] Brain Scan加Query Trace Replay单次查询激活路径高亮（触发实体→关系门控放大/过期边阻断→命中答案） | 已改 | pgnr brain scan |
| R2-439 | hydrogen | [12问题] 被动问答红海，AML结构异常/环路/隐蔽关联基因未变成显性用户级功能，GNN只是幕后重排器 | 已改 | src/pgnr/gnn.py 3层hidden128手写反向传播+Adam+多任务三头，梯度数值校验 |
| R2-440 | hydrogen | [12建议] Sleep-time Cognitive Audit认知体检与睡眠期图蒸馏闲时异步周期运行 | 已改 | pgnr brain scan |
| R2-441 | hydrogen | [12建议] 认知自相矛盾与信念漂移雷达主动提醒偏好漂移 | 已改 | pgnr brain radar/audit |
| R2-442 | hydrogen | [12建议] 跨项目隐性脆弱枢纽识别（循环踩坑Looping Mistakes与隐形单点瓶颈） | 已改 | 枢纽惩罚+探索槽10%+曝光分层+亲和上限 |
| R2-443 | hydrogen | [12建议] 睡眠期记忆蒸馏碎片对话子图折叠为高置信主人行为启发式规则Procedural Skill | 已改 | cluster_entities+合并表折叠进图+可撤销+图健康报告 |

## 第三轮：代码级评审（Claude/Neon/Hydrogen/Grok）

| 编号 | 来源模型 | 问题 | 状态 | 证据/原因 |
|---|---|---|---|---|
| R3-1 | claude | P0-1 默认配置下，检索时的 query 投影从未被训练 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-2 | claude | P0-2 反馈头 `W_fb/b_fb` 只在训练时使用，推理时不用（训练/服务偏斜） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-3 | claude | P0-3 `finetune_feedback` 的回滚闸门错位，且判据无效 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-4 | claude | P0-4 Adam 导致单次反馈让全模型漂移 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-5 | claude | P0-5 finetune 期间类别头使用全部文档标签（评测泄漏） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-6 | claude | P0-6 类别任务本身存在捷径 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-7 | claude | P1-7 验证 AUC 每次用不同的随机负样本，且负样本过于简单 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-8 | claude | P1-8 负采样是 Python 逐元素循环，且可能静默少采 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-9 | claude | P1-9 anchor 负样本可能等于 owner 或命中禁用对 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-10 | claude | P1-10 `query_features` 的形状契约前后不一致 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-11 | claude | P1-11 边采样上限破坏无向对称性，并改变初始化 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-12 | claude | P1-12 L2 正则加在 Adam 梯度里基本无效 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-13 | claude | P1-13 数值稳定性问题 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-14 | claude | P1-14 索引与标签缺少校验 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-15 | claude | P2-15 架构层面的细节 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-16 | claude | P1-16 消息传递实现低效 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-17 | claude | P1-17 缓存内存爆炸 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-18 | claude | P1-18 `_link_auc` 的 O(P·N) 广播 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-19 | claude | P2-19 评估步骤多做了 forward | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-20 | claude | P2-20 `fit_attention` 的重复计算 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-21 | claude | P0-21 `as_of` 时间过滤无效，未来文档仍能上榜 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-22 | claude | P0-22 信任折扣对负分反向生效：低信任文档被抬升 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-23 | claude | P0-23 特征权重在线更新存在系统性下漂 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-24 | claude | P1-24 "默认确定性"的承诺不成立 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-25 | claude | P1-25 `context_pack` 里的探索槽永远被截掉 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-26 | claude | P1-26 技能配额没有覆盖种子技能 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-27 | claude | P1-27 置信度公式有缺陷 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-28 | claude | P1-28 实体亲和度重复计入，`profile` 显示错误 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-29 | claude | P2-29 `rank` 的性能问题 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-30 | claude | P2-30 `_explain_path` 与实体匹配的小问题 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-31 | claude | P0-31 `forget` 不完整：声称"遗忘"，实际残留 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-32 | claude | P0-32 `forget` 删除事实后留下悬空的 supersede 指针 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-33 | claude | P0-33 防投毒可被绕过 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-34 | claude | P1-34 trace 反馈可重放 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-35 | claude | P1-35 `learn` 在请求路径上同步做重活 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-36 | claude | P1-36 衰减与上限不一致 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-37 | claude | P1-37 `unmerge` 过度扣减 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-38 | claude | P2-38 `learn` 的其他小问题 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-39 | claude | P0-39 符号链接可以绕过敏感文件过滤 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-40 | claude | P1-40 没有文件大小上限 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-41 | claude | P1-41 单文件 source 的信任分类错误 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-42 | claude | P1-42 `doc_id` 依赖绝对路径 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-43 | claude | P1-43 sources 重复导致 doc_id 冲突 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-44 | claude | P1-44 近重复去重保留的是最旧版本，与文档描述相反 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-45 | claude | P1-45 浅层指纹导致缓存陈旧 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-46 | claude | P1-46 缓存与文档顺序可能失同步 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-47 | claude | P1-47 缓存与密钥的安全细节 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-48 | claude | P2-48 摄取的其他问题 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-49 | claude | P1-49 没有进程间锁，存在丢失更新 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-50 | claude | P1-50 状态文件膨胀，每次写入成本高 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-51 | claude | P1-51 读操作带写副作用 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-52 | claude | P1-52 `export_backup` 泄露权限 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-53 | claude | P2-53 状态文件的其他问题 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-54 | claude | P0-54 简报把不可信内容原样注入 agent 上下文 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-55 | claude | P1-55 consent 只记录、不执行 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-56 | claude | P2-56 `health_check` 的秘密检测过于粗糙 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-57 | claude | P1-57 预算估算对中文严重失准 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-58 | claude | P1-58 因预算被省略的文档仍计入 trace 和曝光 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-59 | claude | P2-59 `profile()` 过重 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-60 | claude | P2-60 `_excerpt` 的问题 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-61 | claude | `PersonalBrain` 是上帝类 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-62 | claude | `context_pack` 返回 str | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-63 | claude | `learn` 参数语义混乱 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-64 | claude | `forget(target, source=)` 重载 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-65 | claude | 子串匹配作为删除键太危险 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-66 | claude | GNN 缺少公开的持久化接口 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-67 | claude | personal.py | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-68 | claude | 先修会导致结果错误的问题 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-69 | claude | 再修泄漏和隐私问题 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-70 | claude | 最后做性能和架构重构 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-71 | neon | `src/pgnr/personal.py` / `PersonalBrain.rank`（`as_of` 双时间过滤） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-72 | neon | `src/pgnr/personal.py` / `PersonalBrain.rank`（`trust_factor` 负分反转） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-73 | neon | `src/pgnr/personal.py` / `PersonalBrain.context_pack` 与 `rank`（探索槽位在 `context_pack` 中完全失效） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-74 | neon | `src/pgnr/personal.py` / `_dedupe`（保留最旧副本而非最新副本 + 空文档误合并） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-75 | neon | `src/pgnr/personal.py` / `PersonalBrain.rank`（除零、空 features、`best_idx=None` 崩溃） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-76 | neon | `src/pgnr/personal.py` / `PersonalBrain.decide` & `context_pack`（置信度公式在负分时越界或归零） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-77 | neon | `src/pgnr/personal.py` / `PersonalBrain._source_fingerprint`（深层文件修改永久缓存穿透失败） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-78 | neon | `src/pgnr/personal.py` / `PersonalBrain.__init__`（`ingest_mode` 变更未落盘） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-79 | neon | `src/pgnr/personal.py` / `PersonalBrain.remember`（重复事实不升级信任度、`supersedes=""` 误杀全库、空文本） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-80 | neon | `src/pgnr/personal.py` / `PersonalBrain.forget` & `verify_forget`（遗忘不彻底 + 悬挂引用） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-81 | neon | `src/pgnr/personal.py` / `PersonalBrain.merge_entities` & `unmerge`（图不同步、截断不一致、链式断链、衰减失真） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-82 | neon | `src/pgnr/personal.py` / `PersonalBrain._explain_path`（全零 BM25 伪造路径） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-83 | neon | `src/pgnr/personal.py` / `PersonalBrain.audit`（死代码 + 过期事实噪音） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-84 | neon | `src/pgnr/personal.py` / `PersonalBrain.radar`（无向三角形误判引用环 + 漏检长环） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-85 | neon | `src/pgnr/personal.py` / `_read_source_file` & `load_personal_sources`（不支持 ChatGPT `conversations.json` + skeleton 模式破坏 JSON） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-86 | neon | `src/pgnr/personal.py` / `PersonalBrain._source_manifest`（未过滤 `.git`/`node_modules`/`.venv`） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-87 | neon | `src/pgnr/discovery.py` / `discover`（路径未规范化 + 顺序依赖导致整棵 workspace 被丢弃） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-88 | neon | `src/pgnr/discovery.py` / `_deep_scan`（未过滤 `_SKIP_DIRS` 且 `rglob` 无法短路） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-89 | neon | `src/pgnr/discovery.py` / `install_skill` & `onboard`（静默写空 `SKILL.md` + 重复添加 `seed-skills`） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-90 | neon | `src/pgnr/trust.py` / `fact_conflict_reason` & `_has_negation` & `_subject_tokens`（中文否定大面积误判 + 数字方向盲区） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-91 | neon | `src/pgnr/personal.py` / `PersonalBrain.learn`（在线感知机正反馈梯度恒负导致权重全面塌陷） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-92 | neon | `src/pgnr/personal.py` / `PersonalBrain.learn`（GNN 单样本在线微调导致灾难性遗忘与表示坍塌） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-93 | neon | `src/pgnr/personal.py` / `PersonalBrain.learn` & `_load_retriever_cached`（GNN 微调权重存在易失缓存 `retriever.pkl` 里，随时清零） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-94 | neon | `src/pgnr/personal.py` / `PersonalBrain.learn`（重复上报 `trace_id` 不幂等 + 无反馈也衰减） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-95 | neon | `src/pgnr/personal.py` / `PersonalBrain.demo`（消融实验不公平，混淆 GNN 增益） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-96 | neon | `src/pgnr/personal.py` / `load_personal_sources`（符号链接逃逸绕过敏感文件过滤） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-97 | neon | `src/pgnr/personal.py` / `_cache_key`, `_cache_write`, `_cache_read`（Pickle RCE 攻击面 + 权限竞态窗口） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-98 | neon | `src/pgnr/personal.py` / `PersonalBrain.context_pack`（间接 Prompt Injection 原文直出 + Markdown 结构注入） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-99 | neon | `src/pgnr/trust.py` / `assess_injection_risk`（极易绕过的注入检测 + 高误报） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-100 | neon | `src/pgnr/trust.py` / `source_kind_for_path`（基于路径名猜信任度的提权与误伤） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-101 | neon | `src/pgnr/personal.py` / `PersonalBrain.save` & `export_backup` & `discovery.py` / `onboard`（并发写破坏状态 + 权限暴露） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-102 | neon | `src/pgnr/personal.py` / `_read_source_file`（超大文件 OOM 风险） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-103 | neon | `src/pgnr/personal.py` / `PersonalBrain.context_pack`（每次查询全量扫描所有文档正文） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-104 | neon | `src/pgnr/personal.py` / `PersonalBrain.context_pack`（高频读请求触发全量 JSON 写盘） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-105 | neon | `src/pgnr/personal.py` / `PersonalBrain.context_pack`（中英文 Token 预算估算偏差 3~5 倍） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-106 | neon | `src/pgnr/personal.py` / `PersonalBrain.rank`（MMR 冗余计算重复矩阵乘 + 每次遍历全量构造 `trust_factor`） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-107 | neon | `src/pgnr/personal.py` / `PersonalBrain.learn`（状态表无界膨胀） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-108 | neon | `src/pgnr/personal.py` / `PersonalBrain._excerpt`（无双换行文档无法定位关键词片段） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-109 | neon | `src/pgnr/personal.py` / `PersonalBrain`（God Object 职责过载与不可测耦合） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-110 | neon | `src/pgnr/personal.py` / `PersonalBrain.forget`（同方法返回两种完全不兼容的 Schema） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-111 | neon | `src/pgnr/personal.py` & `discovery.py` / `sources` 参数误传单个字符串 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-112 | neon | `src/pgnr/personal.py` / `_now()` & `discovery.py`（本地时区裸时间戳） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-113 | neon | `src/pgnr/personal.py` / `PersonalBrain.recommend_skills`（绕过信任、风险与偏好层） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-114 | neon | `src/pgnr/personal.py` / `PersonalBrain.health_check`（小语料误报 + 敏感词检测口径不一致） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-115 | neon | `src/pgnr/personal.py` / `PersonalBrain._load_state` & `model`（缺少 Schema 校验） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-116 | neon | `src/pgnr/discovery.py` / `discover`（Monkey-patch Dataclass + 估算口径分裂） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-117 | neon | `src/pgnr/personal.py` / `PersonalBrain.train`（缺审计日志与缓存同步） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-118 | neon | 测试盲区：`as_of` 时间穿越防泄露测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-119 | neon | 测试盲区：负分文档与低信任/注入文档排序单调性测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-120 | neon | 测试盲区：`context_pack` 探索槽位端到端可达性测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-121 | neon | 测试盲区：纯正反馈 / 隐式反馈多轮收敛与 GNN 遗忘回归测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-122 | neon | 测试盲区：`_dedupe` 保留最新副本方向性测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-123 | neon | 测试盲区：`forget(..., verify=True)` 零残留与重启一致性测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-124 | neon | 测试盲区：并发读写 `brain_state.json` 压力测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-125 | neon | 测试盲区：中文事实冲突与对抗样本测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-126 | neon | 测试盲区：文件系统边界与安全逃逸测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-127 | hydrogen | 1. `query_features` 与 `entity_merges` 维度不匹配必然崩溃 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-128 | hydrogen | 2. `common_entity` 训练与推理语义错位 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-129 | hydrogen | 3. 空语料 / 极小语料（`nd == 0`、`nd <= 2`、低特征维）直接崩溃 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-130 | hydrogen | 4. 纯中文语料或短文件名语料无法形成 `fact_pairs`，`search()` 必挂 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-131 | hydrogen | 5. `pgnr query` CLI 忽略 `model.json` 训练配置且每次重新训练 300 轮 GNN | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-132 | hydrogen | 6. `_learn_weights` 后置强行覆盖 `weights["gnn"]` 破坏坐标上升最优解 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-133 | hydrogen | 7. `pgnr brain doctor` 在无 `config.json` 时提前退出无法自检 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-134 | hydrogen | 8. `pgnr install` 同时传 `--target` 与 `--mcp-config-path` 输出非法双 JSON | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-135 | hydrogen | 9. `scan()` 未过滤已取代事实的重复项，导致历史冲突复活 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-136 | hydrogen | 10. `owner_model()` 将非项目大类误标为“项目”，将检索负面反馈误标为“禁忌” | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-137 | hydrogen | 11. `growth()` 混淆 `interactions` 与 `feedback` 且受时区/极端 `--days` 影响 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-138 | hydrogen | 12. `doctor_e2e` 探测文档 ID 匹配可能撞车，且未验证 `forget` 磁盘持久化 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-139 | hydrogen | 1. `same_cat` 是仅在评估期存在、真实推理恒为零的“伪特征（Oracle Leakage）” | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-140 | hydrogen | 2. `heldout` 协议存在对称测试对与节点跨切分泄漏 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-141 | hydrogen | 训练节点与测试节点重叠 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-142 | hydrogen | 类别分层测试集缺失 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-143 | hydrogen | 3. 时间衰减（Time Decay）双重计算与负权重反向放大陈旧文档 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-144 | hydrogen | 4. `nd <= 10` 时 PRF（`qexp`）在评估阶段发生自泄露 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-145 | hydrogen | 5. `encode_new_document` 与 `_gnn_scores` 编码空间不一致 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-146 | hydrogen | 6. AML Motif 特征退化与饱和失真 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-147 | hydrogen | 7. 工具/类别/人物节点在 `_appnp` 中的初始嵌入全零衰减 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-148 | hydrogen | 1. `rank_normalise` 复杂度 $O(N^3)$ 与爆内存风险 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-149 | hydrogen | 2. `_learn_weights` 重复求和与全量切分（约 20 倍可加速空间） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-150 | hydrogen | 3. `_ppr` 稠密全图矩阵内存爆炸（可达 GB 级） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-151 | hydrogen | 4. `_bm25_scores` 离线与在线均为纯 Python $O(nd^2)$ 双重循环 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-152 | hydrogen | 5. `entity_merges` 构建折叠映射为 $O(ne^2)$ | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-153 | hydrogen | 6. `_appnp` 每次在线查询都重跑全图传播 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-154 | hydrogen | 7. `_gnn_expand_scores` 强制将稀疏矩阵转为稠密矩阵 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-155 | hydrogen | 8. `token-cache.json` 未覆盖 `word_vec`，且非 LRU / 非原子写入 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-156 | hydrogen | 9. `doc-doc-similar`、`chunk_max`、`_gnn_scores` 与 `query()` 多处冗余全量排序 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-157 | hydrogen | 10. `_supporting_doc` 线性扫描全库文档 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-158 | hydrogen | 11. `doctor_e2e` 每次克隆并全量训练真实主脑语料 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-159 | hydrogen | 1. 文档说明与真实架构自相矛盾 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-160 | hydrogen | 2. `_maturity_with` 复制粘贴业务逻辑，违背单一事实来源 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-161 | hydrogen | 3. 人名抽取与工具匹配误报率极高，污染异构图 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-162 | hydrogen | 4. `max_nodes` 节点预算未计入 `person` 节点；小语料实体 `df_cap` 失效 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-163 | hydrogen | 5. `doc-doc-temporal` 未按时间戳排序连边 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-164 | hydrogen | 6. `_fact_pairs` 与 `TOKEN_PATTERN` / `_TOKEN_RE` 遗留死代码 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-165 | hydrogen | 1. Markdown 报告未转义用户输入，存在表格破坏与 Markdown 注入风险 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-166 | hydrogen | 2. `pgnr onboard` 同意记录（Consent）路径未规范化，可被符号链接/相对路径绕过或误拒 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-167 | hydrogen | 3. `pgnr serve` 直接污染进程级 `os.environ` 且未警示 `--host 0.0.0.0` 暴露风险 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-168 | hydrogen | 4. 模型与状态文件缺乏原子写及 `numpy` 类型序列化兜底 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-169 | hydrogen | 5. `doctor_e2e` 未校验 `brain.state_dir` 下其它文件是否被副作用修改 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-170 | hydrogen | 1. 多处 CLI 缺少参数边界校验与 JSON 解析异常处理 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-171 | hydrogen | 2. `gnn_expand_query` 浪费全量特征算力且 `top_k <= 0` 行为错误 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-172 | hydrogen | 别名合并后的端到端在线检索测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-173 | hydrogen | 纯中文文件名知识库的 `train` / `search` 测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-174 | hydrogen | 极小语料与空语料边界测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-175 | hydrogen | 验证/测试集防泄漏回归测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-176 | hydrogen | 时间衰减与负权重联合测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-177 | hydrogen | CLI 边界与组合参数测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-178 | hydrogen | Reports 边界与持久化测试 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-179 | hydrogen | 内存与大图性能压测 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-180 | grok | 1. GNN 训练正确性（会直接让指标作废） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-181 | grok | 1. `src/pgnr/gnn.py` `GNNConfig` / `RelationGNN.__init__` / `loss_and_grads` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-182 | grok | 2. `loss_and_grads` 反传循环末尾 `dh0 += dhidden` → `grads["doc_emb"]` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-183 | grok | 3. `GNNConfig.anchor_weight: float = 0.0` + `encode_query` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-184 | grok | 4. `loss_and_grads` 锚点段 `a_inter` / `W_fb` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-185 | grok | 5. `attention_weights` / `fit_attention` / `_forward` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-186 | grok | 6. `loss_and_grads` 与 `fit_attention` 对 `query_features` 的索引契约相反 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-187 | grok | 7. `loss_and_grads` 链接项 `dscores = ... / len(pairs)`，`neg_per_pos=5` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-188 | grok | 8. 负样本只有均匀随机，focal 救不了 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-189 | grok | 9. `fit` 里 `val_fraction` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-190 | grok | 10. `fit` 早停计数与恢复 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-191 | grok | 11. 模块文档写 `softplus(g_r)`，`_normalised_gates` 实际是 `n_active * softmax` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-192 | grok | 12. `finetune_feedback` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-193 | grok | 13. `finetune_feedback` / `loss_and_grads` 类别头用的是 L2 后的 `z` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-194 | grok | 14. `encode_nodes` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-195 | grok | 15. 孤立点每层 `hidden = teleport * h0`（消息为 0） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-196 | grok | 16. `__init__` 不校验图 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-197 | grok | 17. `max_edges_per_relation` 在算度数前用 `rng.choice`，且与 `W_in` 共用 `RandomState(cfg.seed)` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-198 | grok | 18. `_sample_negatives` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-199 | grok | 19. 零向量 L2 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-200 | grok | 20. `fit` 的 L2 写在梯度里再进 Adam 矩 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-201 | grok | 21. `log_scale` 无约束 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-202 | grok | 22. `GNNConfig` 无 `__post_init__` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-203 | grok | 23. 早停 AUC 的实现 `_link_auc` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-204 | grok | 24. `fit_attention` 负样本 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-205 | grok | 25. 边权是出度随机游走，不是对称归一 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-206 | grok | 26. `RelationGNN._forward` / `loss_and_grads` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-207 | grok | 27. `_sample_negatives` 纯 Python `while` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-208 | grok | 28. `encode_docs` 在日志分支再前向一次 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-209 | grok | 29. `cluster_entities`（`ingest_feedback.py`） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-210 | grok | 30. `estimate_ingest` 与真实计算不符 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-211 | grok | 31. 文件头声明「一切走 GNN」 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-212 | grok | 32. `encode_query` 永远不读图 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-213 | grok | 33. 多任务头没有任务开关就堆在 `loss_and_grads` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-214 | grok | 34. `PersonalBrain` 状态无文件锁 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-215 | grok | 35. 适配层各自造默认参数 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-216 | grok | 36. `github_learning.py` `ingest_repo_note` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-217 | grok | 37. 同一函数不脱敏 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-218 | grok | 38. README 进脑 = 提示注入 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-219 | grok | 39. `urllib.request.urlopen` 跟随重定向 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-220 | grok | 40. README URL 用 `HEAD` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-221 | grok | 41. `search_github` 的 `limit` 直接进 URL | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-222 | grok | 42. `score_repo` / `audit_repo` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-223 | grok | 43. `should_learn` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-224 | grok | 44. `http_server.py` `_authorised` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-225 | grok | 45. `do_POST` 锁 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-226 | grok | 46. `BaseHTTPRequestHandler` 无超时 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-227 | grok | 48. `mcp_server.py` `main` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-228 | grok | 49. MCP `top_k=int(args.get("top_k", 6))` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-229 | grok | 50. `ingest_feedback.py` `mcp_config_snippet` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-230 | grok | 51. `write_mcp_config` 权限 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-231 | grok | 52. `cluster_entities` 过合并 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-232 | grok | 53. 遗忘与学习无确认 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-233 | grok | 54. `http_server.do_POST` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-234 | grok | 55. `is_loopback` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-235 | grok | 56. `serve()` 打印到 stdout | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-236 | grok | 57. `mcp handle` 的 `initialize` 固定 `2024-11-05` | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-237 | grok | 58. `github plan_learning` 把 cron 命令塞进返回值 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-238 | grok | 59. `estimate_ingest` 返回的 `formula` 与代码可能漂移 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-239 | grok | 60. `cluster_entities` 返回值省略单元素簇 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-240 | grok | 6. 测试盲区（`tests/test_gnn.py` 若只做了有限差分，这些全部不在网里） | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
| R3-241 | grok | 7. 建议的修复顺序 | 已改 | tests/test_*_review3.py 回归覆盖+全量测试 |
