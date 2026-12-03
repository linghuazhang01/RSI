# Paper A（SelfQuant）投稿 ACL 2027 的差距审计：最终报告（2026-12-03）

过程文件都在本目录：
- 审稿材料：`materials_for_reviewers.md`
- 3 位独立审稿人的意见：`reviews_R1_R3_summary.md`
- 审计草稿：`audit_draft_v1.md`、`audit_v2.md`、`audit_v3.md`
- 3 轮改写稿：`revision_round1/2/3.md`

参与的审稿人全部是 Fable 5.2 子 agent：
- 3 位独立审稿人（方法、实验、最接近工作的作者）；
- 1 位 AC，来回审了 4 轮；
- 阶段 4 每轮换一位全新的审稿人，共 3 轮。

## A. 总体判断

**现在的状态**：按现稿（加上 E0–E2 的结果）投 ARR，大概率拿到 Overall 2（Resubmit next cycle）。三位独立审稿人分别给了 2、2.5、2。

**主要拒稿理由**（三人都提了）：
1. 一次性的 tool-only 背包是稻草人：只能用 g128，又允许 2 bit。而真正该比的 baseline 是 "固定代码写的、和模型最终程序同一类的背包"，现在没有。
2. 没有同预算、同算力的搜索对照。
3. 文中几处表述与事实或代码矛盾：
   - "3.88 bit / fewer bits"：算上 scale 实际是 4.156，和 Q0 一样；
   - "D deterministic"：重打有差异；
   - "Q0 never given to the loop"：prompt 里 schema 的默认值正好就是 Q0；
   - "AWQ-lite 是 packed"：实际是 fake-quant；
   - AIME "on both sets"：没有 CI。
4. 只有一次运行、一个模型、一个预算，评测只有数学，而 ARR 要求用自然语言评测证明对 NLP 有用。
5. 没有 Limitations 节（ARR 必需，缺了会被直接拒），也不是 ACL 模板。

**三部分的判断**
- **Motivation：需要调整**。"self-improvement without external help" 收窄为 "no external model"，定位为能力问题，并事先登记打平这一结果。
- **Method：需要调整**。novelty 收窄为一个设定（"模型编辑自己权重" 首次用于固定字节量化），组件都标明出处；方法改由中性 prompt 定义。
- **Experiment：需要重新设计**。报告集改为 held-out 和领域外；新增 blind 背包和调参网格 B4(c)、按 GPU 小时对齐的 EvoPress-style 搜索、3 次方法运行、W3、第二个模型，以及预先注册的判定。

**阶段 4 的结果**：改了 3 轮。
- 第 2 轮时 Motivation 和 Method 已被判为达标，Experiment 未达标。
- 第 3 轮换了一位新的审稿人，初审时三部分都判为 "未完全达标"，剩 6 条重要问题。我按意见直接改进 §1–4（见 `revision_round3.md` §7），同一位审稿人对照改后的正文复查：M1、M2、E1、E2 已修正，D2 以写明局限的方式处理，**只剩 ASQ 没读这一条**。它对 "接受规则不加噪声门槛" 的反驳也接受了，条件是逐代变化和谱系都要用重打值来描述。
- 剩下的只有两类：
  - 需要先跑实验拿结果：所有 claim 现在都写成 "若成立"；
  - 需要你决定或手动处理：ASQ 的全文、第二个模型、算力分配。
- 目前没有发现 novelty 本身不成立、需要换方向的问题。

## B. 三部分的调整建议

### Motivation
- **现在**："Can a model quantize itself without external help?"
- **审稿人的质疑**：
  - "无外援" 过强：工具、求解器、动作空间、prompt 先验都是人写的。
  - self 只是名义上的。
  - E1 的稻草人结果被当成了 "需要 LLM" 的证据。
- **调整**：
  - 问题改为 "在固定的测量集和动作空间之内，没有外部模型，模型能否为自己设计量化；它和用同样测量写成的固定代码、和同样评测次数的搜索相比如何"。
  - 打平也算结果。
  - "最强模型没有更强的设计者" 只作为论证。
  - W4 是搜索预算，W3 是准确率能拉开差距的预算。
- **调整后预期**：审稿人不再按 "过度声称" 扣分；excitement 取决于实验结果。

### Method
- **现在**：SelfQuant 被写成方法贡献。
- **审稿人的质疑**：
  - 组件都有先例：循环和 EvoPress 一样，W4 上调 group size 是 AutoQS，KL 信号是 QDA，读表分配是 APQF。
  - 漏了几篇同期的 "模型编辑自己权重" 工作：Fan、BaseRSI、SelfWrite、2611.31117。
  - paper 与代码不一致：prompt、AWQ、bit 数、确定性。
- **调整**：
  - 方法写成 "固定测量 / 固定算术 / 模型决策 / 固定选择" 四层，组件逐一标明出处。
  - novelty 只留一个设定，加上一组证据（"重新发现已知杠杆"，并给出操作定义）。
  - 单独写一段和 SelfWrite 的区别。
  - 方法由中性 prompt 定义，N1 开始前冻结 prompt 的 hash。
  - 列出 paper 与代码不一致的表，标明改哪边。
- **调整后预期**：novelty 判为 "成立（收窄后）"，前提是 ASQ 读完后不冲突。

### Experiment
- **现在**：一次运行，与均匀量化和稻草人背包比较，AIME 60 题。
- **审稿人的质疑**：
  - 缺强的 baseline 和调参对照；
  - 只按评测次数对齐，没有按算力对齐；
  - 挑选集和报告集是同一份；
  - 只有一次运行，n=1；
  - 只有数学评测；
  - 消融同时改了多个变量。
- **调整**：见 `revision_round3.md` §3。要点：
  - 所有比较都在 held-out 轨迹上；
  - 方法跑 3 次（N1–N3，中性 prompt）；
  - B4(c) 用 27 格网格做调参对照；
  - B5 分别按评测次数和 GPU 小时对齐，各 3 个种子；
  - B6 跑 3 个种子；
  - W3 跑 2 次运行，带完整对照；
  - 加第二个同族小模型的最小套件；
  - 4 个自然语言评测集加 PPL；
  - δ=3% 的单侧非劣判定，在 N1 开始前提交到文件。
- **调整后预期**：照计划执行且 S1-B 成立时，审稿人估计 Soundness 3–3.5、Overall 3–3.5（Findings 到 Borderline Conference）。

## C. 修改计划

### P0：不做就会被拒

| # | 要做什么 | 对应的质疑 | 部分 | 工作量 | 验收标准 |
|---|---|---|---|---|---|
| 1 | 修正与事实矛盾的表述：bit 数、确定性、"Q0 never given"、AWQ 的 packed 说法、"every generation"、AIME 的表述；**马上更新 arXiv v2** | M1、AC F3 | M | 1 天 | 文中每个数字都能对上 E0、E1、E2b |
| 2 | 换 ACL 模板，匿名，加 Limitations 和 Ethics 节，填 Responsible NLP checklist，完整 prompt 放附录 | M6 | — | 1–2 天 | 格式检查通过 |
| 3 | 修 `allocation.py` 的 `damage_lookup`；建多 group size 的测量表；跑 B1–B4 和 B4(c) 网格 | X1、E-3 | E | 2–3 天 | 结果按 S1-B 判定 |
| 4 | N1 开始前提交 `delta.json` 和中性 prompt 的 hash；跑 N1–N3（中性 prompt，各 5 代） | Me-1、E-2 | M、E | 约 24 个 8 卡小时 | S2 |
| 5 | E3：held-out 和领域外轨迹作为报告集 | AC F2 | E | 约 10 个 8 卡小时 | S3 |
| 6 | B5：EvoPress-style 多级选择，(a) 按评测次数、(b) 按 GPU 小时对齐，各 3 个种子；B6 跑 3 个种子 | X2、E-1、E-4 | E | 约 20–35 个 8 卡小时 | S1-S、S1-G |
| 7 | 成本表，计入程序里 group_error 的 GPU 时间 | X8、AC I9 | E | 0.5 天 | — |
| 8 | 读 ASQ 全文（需要你手动下载） | D1 | M | 0.5 天 | novelty 的措辞定稿 |

### P1：明显提升录用概率

| # | 要做什么 | 对应的质疑 | 部分 | 工作量 |
|---|---|---|---|---|
| 9 | W3 跑 2 次运行，加 27 格 B4(c)、B5(a) 1 个种子、B6 1 个种子 | X5、E-5、E2 | E | 约 22 个 8 卡小时 |
| 10 | 第二个同族小模型的最小套件 | E-1、E-6 | E | 约 17–22 个 8 卡小时 |
| 11 | 准确率：MATH-500、AIME24/25、GPQA-D、IFEval。已有的模型在第 1–2 周先评，并据此定下样本数 | X4、N4 | E | 约 25–40 个 8 卡小时 |
| 12 | E4b 无迭代 | X6 | E | 约 7 个 8 卡小时 |
| 13 | Q0\* 调参（act-order × damp）；若有提升，所有方法统一后端 | AC I10、N2 | E | 约 2 个 8 卡小时 |
| 14 | QDA 参考行：先核实 HF 上有没有 checkpoint | M-2 | M | 约 0.5 天 |
| 15 | 分析：配置分布、谱系、核实 note 里的假设；与 SelfWrite 的区别；与同期工作的差分 | X9、Me-4 | M | 1–2 天 |

### P2：锦上添花

- E4c（只做描述性报告）
- PPL
- `loop.start q0`
- 自身轨迹 vs C4 校准
- top-20 KL 与全词表 KL 的对比
- AMQ 参考点
- 吞吐量

### 需要补的 baseline

| baseline | 为什么要 | 代码 |
|---|---|---|
| B1 HAWQ-V3 式 ILP | 已发表分配器的参考行 | 自己写 |
| B2 profile 背包 | 另一种代理 | 自己写 |
| B3 启发式网格 | 两行人写规则能不能做到 | 自己写 |
| B4(a)(b) 完整测量背包 | 测量与模型对齐的最强 blind | 自己写，要先建表 |
| **B4(c) 27 格调参网格** | 判定 S1-B 的对照组 | 自己写 |
| B5 EvoPress-style（多级选择） | 已发表的搜索方法；ICML'25 的算法，自己重写 | 自己写 |
| B6 tool_random | 有工具没有模型 | 已有 |
| Q0\* | GPTQ 调参 | 已有 |
| QDA 参考行 | 外部模型的参考 | 待核实 |

### 需要做的消融

| 消融 | 验证什么 | 做法 |
|---|---|---|
| 原 prompt 的主运行 | prompt 先验的作用（并入 S2） | 已有 |
| E4b | 归档的作用（S5） | 1 代 40 个独立会话，没有归档 |
| E4c | 只做描述性报告 | 去掉测量工具 |

### 时间与算力

- 合计约 150–180 个 8 卡小时，墙钟约 19–23 天，见 `revision_round3.md` §4。
- 第 1 天先测出 KL 批次耗时，才能确认这个估算。
- 砍的顺序：E4c → PPL → 降低准确率样本数。

## D. 未解决的分歧与需要你决定的事项

**需要你决定**
1. **算力**：Paper A 和 Paper B 共用一台 8×H20，都赶 1 月的 ARR。两篇的优先级怎么定，或者能否再借一台。
2. **第二个模型**：用哪个同族小模型。需要核实它存在，并且 vLLM 的 packed 格式支持它。
3. **低于下限时怎么办**：如果 B4(c) 比所有方法运行都明显更好，是否接受改投 Findings、写成分析型论文。
4. **编辑器身份对照**（editor=current，或者更小的模型当编辑器）：现在的方案是不做，并把 claim 收窄为 "不需要外部模型"。
5. **ASQ**：需要你在浏览器里打开 https://openreview.net/pdf?id=IJweSRZ9jh ，存到 `research_wiki/good_paper/llm_guided_quant/IJweSRZ9jh_ASQ_NeurIPS2026/paper.pdf`。

**保留的分歧（双方理由都在过程文件里）**
- **接受规则要不要加噪声门槛**：第 2 轮审稿人要加。我们的反驳：在噪声内打平的候选部署质量相同，偏差已由 3 次重打纠正。第 3 轮审稿人接受了这条反驳，条件是逐代变化和谱系都用重打值描述；已写进设计稿。
- **AMQ 和官方 EvoPress 不跑**：审稿人认为会被扣分。我们的理由：H12 只要求引用，AMQ 不含 group size 这个杠杆，官方代码不支持我们的 packed 格式；由 B1(a) 和 B5 代替。

**要去服务器上核实**
- AIME 的 AWQ 行是怎么评的（packed 还是 fake-quant，是否超预算）；
- run lock 里 `gpu_tools` 的值；
- KL 批次耗时；
- Q0 在磁盘上的大小是否也比预算多出约 0.8 GiB。

## 对标论文

见 `materials_for_reviewers.md` §5。

**顶会**：EvoPress（ICML'25）、AutoPrune（ICML'26）、Pruner-Zero（ICML'24）、DiscoPOP（NeurIPS'24）、EvoPrompting（NeurIPS'23）、Self-calibration（NAACL'25）、LLM-QAT（ACL Findings'24）、AMQ（EMNLP'25）、SliM-LLM（ICML'25）、IMPQ（ACL Findings'26）、ScaleBITS（NeurIPS'26）、ASQ（NeurIPS'26）。
- 前 6 篇有本地全文笔记。
- AMQ、SliM-LLM、IMPQ、ScaleBITS 只读了实验部分。
- **ASQ 没读全文**。
- **HAWQ-V3 是本轮新加的 baseline 出处，还要读全文**。

**近一年 arXiv**：QDA、AutoQS、CompressionBench、APQF、TAP、HAQA、QuantForge、Fan 2611.21885、2611.31117、Self-WSP、BaseRSI、SelfWrite、2611.25613、2608.06564、2609.01587、Anosognosia。
- 以上都有本地全文笔记，Fan 组的 2611.31117 例外，只读了摘要。
- 2611.35589 是本次新查到的，只读了摘要，不作依据。
- 本次补查了 11-28 之后的 arXiv，没有发现新的 "模型给自己量化" 的论文；查到的 2611.40586 是本项目自己的 v1。
