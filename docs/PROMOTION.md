# Promotion kit（传播包）

## GitHub repository
- Name: `personal-graph-neural-brain`
- Description: "Agent skill based on anti-money-laundering graph-neural-network
  training, originated by Li Jing (JING): your agent discovers your material,
  trains a personal graph brain on it, learns on GitHub, and knows you better
  with every task. Local-first, no API key."
- Topics: ai-agent, agent-skills, graph-neural-network, personal-ai,
  agent-memory, rag, knowledge-graph, mcp, anti-money-laundering,
  local-first, llm, personalization
- Social preview: assets/cover.png (1280x640, uploaded in repo Settings)
- Pinned issue: "Show us your maturity score" — users post profile output.

## One-liner install
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git" && pgnr discover --deep

## Announcement (CN)
我把反洗钱图神经网络那套搬到了个人智能体上：实体、关系、传播、种子扩散、
研判反馈。装上这个技能，智能体先自动识别你的记忆/技能/笔记，同意后全部建图
训练，干活前查图、干完喂反馈，还会定期去GitHub学AI Agent新打法。
本地优先，无需密钥。李靖提出，开源 MIT。

## Announcement (EN)
I transferred AML graph-neural-network training to personal agents:
entities, typed relations, propagation, seed expansion, disposition
feedback. Install the skill and your agent discovers your memory/skills/
notes, trains a personal graph brain on them with your consent, learns
from every task, and runs bounded GitHub learning rounds to keep improving.
Local-first, no API key. Originated by Li Jing (JING), MIT.

## Demo script (60 seconds)
1. pgnr discover --deep        # it finds the person's material
2. pgnr onboard --yes          # consent, graph, training, maturity
3. pgnr brain interview        # five questions, day-one understanding
4. pgnr brain context --task "prepare pricing decision"
5. pgnr learn plan             # conditional GitHub learning
6. pgnr brain export-graph     # show the brain

## 执行清单状态（Execution checklist status）

更新：2027-01-02（线D文档轮，未推送）。

| 项 | 状态 | 备注 |
|---|---|---|
| GitHub 仓库公开（personal-graph-neural-brain） | ✅ 已发布 | 含 12 个 topics、MIT、README 渲染已验 |
| Kaggle 公开 kernel（从 GitHub 安装演示） | ✅ 已发布 | seed-only onboard 演示 |
| GitHub Release 资产（zip） | ✅ 已发布 | 版本以 Releases 页为准 |
| README 中英同构瘦身 + 测试徽章 184 | ✅ 本轮完成，待推送 | 530/623 行 → 各 262 行；184 为 tests/ 实际 test_ 函数数 |
| demo.gif 终端风格重录（装上→识别→同意→训练→上下文包） | ✅ 本轮完成，待推送 | PIL 脚本生成，已看图验 |
| 仓库卫生 .gitignore（.mypy_cache/.pytest_cache/artifacts） | ✅ 本轮完成，待推送 | artifacts/ 原已有，本轮补两缓存目录 |
| Social preview（assets/cover.png 上传 Settings） | ⏳ 待核实 | 文件已备，Settings 上传状态需在 GitHub 页面确认 |
| Pinned issue「Show us your maturity score」 | ⏳ 待办 | 需在 GitHub 建 issue 并置顶 |
| 中英文 announcement 对外发布（Moments/X 等） | ⏳ 待靖拍板 | 文案已备（上），发布渠道与时机由靖定 |
| PyPI 发布 | 🚫 不做 | 靖 2027-01-02 明确不用发，除非他重开 |
