# Paper A（SelfQuant）投稿版设计稿：第 1 轮改写（2026-12-03）

目标：ACL 2027（ARR 2027 年 1 月截稿），长文 8 页。

依据：
- 审计 `audit_v3.md`；
- 三位独立审稿人（`reviews_R1_R3_summary.md`）；
- AC 的两轮意见；
- 对标表 `materials_for_reviewers.md` §5。

关于数字：凡是还没跑的实验，结果都写成"预期 / 若成立"，对应的验收标准见 §3.6。英文句子是拟写进 paper 的原文。

---

## 1. Motivation

### 1.1 问题

Weight-only PTQ 是把推理模型放进固定显存的标准做法。但在固定字节预算下，"每组用几 bit、多大 group size" 这种非均匀分配，至今仍靠人来设计：
- 经验规则：llama.cpp k-quant 的 `use_more_bits`；
- 人选的代理加背包：HAWQ、llama.cpp `--target-bpw`；
- 外部搜索算法：EvoPress（ICML'25）、AMQ（EMNLP'25）；
- 最近还有前沿外部 agent：QDA（Claude Code + Opus 5.5）、CompressionBench（编码 agent）、AutoQS（外部 API LLM）。

### 1.2 证据：为什么这是一个真实的问题

1. **分配是必要的，但闭式规则做不好。**
   - 本文 E1：同一个背包，用 profile 或 Hessian 两种廉价代理，只允许 g128 时，比均匀 W4 差 177% 和 265%。
   - 2608.06564（预印本）：按敏感度分配，16 次里有 6 次输给它自己的反序。
   - EvoPress 原文：DP 在 3 bit 下不如均匀。
   - 所以代理加求解器不能直接给出好的分配，需要有人从反馈中做决策。（数字来自本文 E1 和所引论文。）
2. **现有的自动设计都依赖比被压缩模型更强的外部智能。**
   - QDA 用 Opus 5.5，CompressionBench 用前沿编码 agent，AutoQS 用外部 API LLM。
   - CompressionBench 把 "压缩后的模型再压缩自己" 列为未来工作（p.12）；DiscoPOP 把 "用产出的模型自己写代码" 列为未来工作。
3. **这对最强的模型尤其要紧：它们没有更强的设计者可借。** 这是论证，不是实验结论；在 Limitations 里写明它是动机，不是已验证的结论。

### 1.3 问题定义与研究问题

> Can a reasoning model design the quantization of its own weights under a fixed byte budget, with no stronger model, teacher or gold label in the loop — and does it find something that the fixed-code allocators and search baselines it is compared with do not?

三个子问题，每个对应一组实验：
- **RQ1（sufficiency）**：在相同的测量和评测次数下，模型自己写的配置在 held-out 轨迹上能否达到或超过 blind 固定代码和搜索 baseline？
- **RQ2（what it found）**：模型发现了什么配方？配方能否写成固定代码？配方是怎么从反馈里得到的？
- **RQ3（does it transfer）**：自参照的 KL 提升，在领域外文本和自然语言任务上能否保持，至少不劣于 Q0？

### 1.4 如何导出方法

难点来自 "没有外援"，每个难点对应方法的一个部件：
- 没有外部标签和 judge → 目标定义在模型自己的推理轨迹上，用 KL 到 M0。这一做法沿用 QDA 和 self-calibration，不作为贡献。
- 模型不能内省自己的权重 → 用固定代码测量表，模型自己写分析程序。
- 结果必须可部署 → 按字节检查的 packed 导出。
- 单次会话的先验不够（第 1 代全部比 Q0 差）→ 跨代归档，提供反馈。

### 1.5 本轮改动

| 改动 | 回应的质疑 |
|---|---|
| motivation 从 "self-improvement without external help" 收窄为 "不需要更强的模型"，新增 RQ1–RQ3 | R3 W2；M3；AC I8 |
| "最强模型没有更强设计者" 降为论证，写进 Limitations | R3：动机不能当证据 |
| 证据段加入 E1 稻草人结果的正确解读：说明代理不足，不说明 LLM 更好 | R1 W3；R2 W2 |

---

## 2. Method

### 2.1 整体

SelfQuant 一共四层：
1. **固定的测量层**：profile、多 group size 的 Hessian、activation、bytes 四张表。
2. **固定的算术层**：字节计算、`solve_allocation` 背包、`group_error`。
3. **模型的决策层**：用哪个代理、怎么校准、选哪些 bit 和 group size、如何根据归档调整。这一层写成可执行的 `main(api)` 程序。
4. **固定的选择层**：KL 最低且低于 incumbent 的被接受。

每代 K=8 个独立会话。决策者是冻结的 BF16 M0，被量化的始终是 M0 的原始权重。

### 2.2 各部件：解决的问题、设计理由、相对最接近工作的差异

| 部件 | 解决的问题 | 设计理由 | 最接近的工作与差异 |
|---|---|---|---|
| 目标：在 M0 自写的 256 条思考轨迹上算 top-20 KL（式 1） | 没有标签和 judge | 最小值就是 M0 本身，不会奖励超出 M0 能力的东西；teacher forcing 只消除采样噪声，packed kernel 本身的非确定性会让同一配置重打相差 ≤0.3%，报告时用 3 次重打的均值 | QDA 用同一信号，本文明说继承 |
| 自校准：M0 自答 400 题 | 环里不能有外部数据 | 让 GPTQ Hessian 覆盖推理 token | self-calibration（NAACL'25） |
| 测量表与 group_error | 模型不能内省自己的权重 | 只给测量，不给答案；没有任何工具返回 D | APQF 让外部 LLM 读敏感度表；差异只在决策者是谁，不单列为贡献 |
| 程序化决策 | 决策要可执行、可审计 | 程序可以复现、可以读，便于做 RQ2 的分析 | AutoQS 输出 SEARCH/REPLACE 块，QDA 输出配方 |
| 跨代归档与接受规则 | 单次会话的先验不够 | E0：第 1 代 8/8 都比 Q0 差，第 2 代读到分数后追平 | EvoPress 的 (1+λ) 精英选择；本文明说选择规则就是它，差异只在提议者 |
| packed 导出与字节检查 | 结果必须可部署，预算不能偷用 | 在真实部署的模型上打分 | 工程上更严谨，不列为贡献 |

### 2.3 Novelty（收窄后）

1. **设定**：在固定字节预算下，环里唯一的智能就是被量化模型自己的 BF16 权重，没有外部模型、teacher 或标签。
   - 已发表的工作里没有这个设定。与之最接近的预印本（QDA、AutoQS、CompressionBench）都用外部智能。
   - 措辞要准确：决策者是**未量化的** M0，不是被压缩后的副本。
2. **证据（取决于实验结果）**：一个开源 27B 模型在这个设定下，从自己的反馈中发现了一个非平凡的配方，并且它与 blind baseline、搜索 baseline 的比较结果如何（RQ1、RQ2）。
   - 对照两个负面先例：Self-WSP 和随机打平；2611.25613 中 LLM 和规则打平。所以无论正面还是打平，结论都有信息量。
3. **不声称**：
   - 循环、选择规则、KL 指标、动作空间是新的；
   - 联合空间或 packed 合法性是 novelty；
   - "self" 比外部编辑者更好；
   - 超过 QDA；
   - 内省能力。

### 2.4 隐含假设与失效情况（写进 Limitations）

- 编辑者要有足够的代码和推理能力。更小的模型可能不行，本文没有验证。
- 人写的部分：测量表、求解器、动作空间、接受规则，以及 prompt 里的格式说明。只能说 "环里没有外部模型"，不能说 "没有人的帮助"。
- 主结果由中性 prompt 的运行支撑：去掉了 Q0 默认值示例、具体分配示例和可加性先验。原 prompt 的运行作为对照，完整 prompt 放附录。
- 编辑器成本远高于一次性 GPTQ：每代约 1.2 h × 8 张 H20。
- KL 的提升只在推理文本分布上验证过，领域外的效果见 RQ3。
- 只有一个模型族。

### 2.5 paper 与代码必须一致之处（需要改哪边）

| 项 | 现状 | 改哪边 |
|---|---|---|
| bit 数 | 正文写 3.88，只算编码 bit；含 scale 是 4.156 | 改 paper：报含 scale 的值，编码 bit 放括号里 |
| "D deterministic" | 实测重打有差异 | 改 paper |
| "Q0 never given" | prompt 的 schema 默认值就是 Q0 | 改 paper，并以中性 prompt 的运行为主结果 |
| AWQ-lite 是 packed | 实际是 fake-quant，且略超预算 | 改 paper（AIME 行怎么评的，回服务器查） |
| `damage_lookup` 忽略 group size | 现在只有 g128 的表，暂时不出错 | 改代码，跑 blind ⑤ 之前修 |
| 最终程序可以在 GPU 上调用 group_error | paper 没写，成本也没算 | 改 paper：写进方法和成本表 |
| profile 表来自 64 条 ≤512 token 的 RTN 前向 | paper 没写 | 改 paper |

### 2.6 本轮改动

| 改动 | 回应的质疑 |
|---|---|
| 方法写成四层，每层标明是固定代码还是模型决策 | R1 W2；M5 |
| 每个部件标明继承自谁 | R3 的 novelty 差分；M9 |
| novelty 收窄为一个设定加一组证据 | AC I8 |
| 新增假设与失效、paper–代码一致性两张表 | R1 W1/W4/W6/W8；AC F3 |

---

## 3. Experiment

### 3.1 设置

**模型与评测集**
- 模型：Qwen3.8-27B；主预算 W4 g128 packed（17.38 GiB），附加 W3（14.52 GiB）。
- 挑选集：M0 自写的 256 条 DAPO-Math 轨迹。
- **报告集**（所有比较都以它为准），两部分：
  - (i) 领域内 held-out：另取 256 题，M0 换种子作答，不参与挑选；
  - (ii) 领域外：M0 自写的通用对话轨迹和代码轨迹，各 256 条。

**打分协议**
- 主比较定在 41 次评测：1 个起点 + 5 代 × 8。
- 81 次评测只作为主运行的延伸。
- 每个最终配置都在同一批里重打 3 次取均值，统计用配对 bootstrap（按轨迹）。

### 3.2 claim 与实验的对应

| Claim | 实验 | 打分集 | 判定 |
|---|---|---|---|
| C1：无外援的自量化能达到或超过 blind 固定代码和搜索（RQ1） | 3 次运行 vs B1–B6 | held-out (i) | §3.6 的 S1 |
| C2：模型发现了非平凡配方，且配方能写成固定代码（RQ2） | E0 谱系与配置分析；distilled ②；note 核实 | — | ② 在 held-out 上与 SelfQuant 的差距在噪声内 |
| C3：提升能迁移，至少不劣于 Q0（RQ3） | 领域外 KL；准确率 | (ii)；MATH-500 + AIME + GPQA-D + IFEval | §3.6 的 S3、S4 |
| C4：反馈和测量都有作用 | E4b、E4c | held-out (i) | §3.6 的 S5 |
| C5：结果不依赖 prompt 先验和单个种子 | E4a-1（换种子）、E4a-2（中性 prompt） | held-out (i) | §3.6 的 S2 |

### 3.3 Baseline 与公平设置

| 编号 | baseline | 类别 | 为什么要 | 代码 | 成本 |
|---|---|---|---|---|---|
| B0 | 均匀 GPTQ W4 g128，Q0；外加调过参的 Q0\*（act-order × damp） | 均匀 | 定义预算；回应 "13% 是不是在 GPTQ 调参范围内" | 有 | 3 次 KL |
| B1 | Hessian 背包，{3,4} × {32,64,128}，人设 gs 系数（①） | blind 固定代码 | 最强的简单 baseline | 自己写 | CPU + 1 次 KL |
| B2 | Profile 背包，同一空间（③） | blind | 另一种代理 | 自己写 | 1 次 KL |
| B3 | 启发式网格 k ∈ {4,8,12,16}（④） | blind | "两行人写规则能不能做到" | 自己写 | 4 次 KL |
| B4 | 完整多 group size 测量表 + 精确背包（⑤）。主版本限定 {3,4} bit、GPTQ；另跑一个全动作空间的点 | blind，测量与模型对齐 | 最强 blind，并回应 group_error 的信息优势。注意：限定 {3,4} bit 用到了运行里学到的知识（第 3 代扔掉了 8 bit），这对 baseline 有利，正文标明 | 自己写 + 建表 | 建表约数 GPU 小时 + 2 次 KL |
| B5 | EvoPress-style：level switch + 多级选择（λ=32，粗筛 → 256 条完整打分）；3 个种子 | 搜索（ICML'25） | 已发表的搜索 baseline，H12 要求 | 自己重写，不用官方代码（原因见附录） | 每种子 41 次完整评测加粗筛。粗筛子集只从挑选集里抽；粗筛用几条轨迹，先在服务器上用已有 61 个候选的逐条 KL 检查（只用 CPU）：16 条和 256 条的 Spearman ≥ 0.8 才用 16 条，否则用 64 条。GPU 时间按实测墙钟计（含导出和 vLLM 加载）。另有 1 个种子做 GPU 小时对齐。第 1 天计时后若粗筛总量不可行，退回无粗筛的 41 次完整评测，并在正文写明 |
| B6 | tool_random：同一个 `solve_allocation`，参数随机；3 个种子 | 去掉模型 | 把模型换成随机，看模型的作用 | 有 | 每种子 41 次 |
| — | distilled ②：把模型的配方写成固定代码 | 只作分析 | 用于 RQ2，不参与输赢 | 自己写 | 1 次 KL |
| — | RTN、AWQ-style：参考行 | 参考 | 惯例 | 有 | 已有 |

**公平性**
- 所有方法共享 M0、层缓存、自校准 Hessian、预算、packed 格式和打分集。
- 搜索 baseline 从 Q0 出发，SelfQuant 从 BF16 出发。这对 baseline 有利，正文写明。
- 成本表列出每种方法的编辑器 GPU 小时和 token、程序里 group_error 的 GPU 时间、建表开销、KL 评测次数和批次耗时。
- AMQ 不跑，正文写明理由：H12 只要求引用已发表的工作，H13 只要求支撑 claim 所需的对照；而 AMQ 的动作空间不含 group size，预测器还要另外训练。列为 P2。
- 自校准的措辞：`method.tex:144-149` 不再断言 "在自身轨迹上比在通用文本上更好"，改成只陈述这样设计的理由（没有外部数据），直到 P2 的消融做出来。

### 3.4 消融（每个只改一个变量）

| 消融 | 验证的 claim | 做法 | 对照组 | 指标 | 预期 | 结果相反说明什么 |
|---|---|---|---|---|---|---|
| E4a-1 / E4a-3 换种子 | C5：运行间方差，并定出 δ | 原 prompt，编辑器种子各加一个偏移，5 代 | 主运行第 5 代 | held-out KL | 低于 Q0 至少 8% | 方差大：报均值和范围，主张改成 "大多数运行" |
| E4a-2 中性 prompt | C5：prompt 先验 | 去掉 3 处先验，其他不变（另一个种子；prompt 和种子同时变了，所以只拿它和种子差异范围比，不单独归因） | E4a-1 和主运行的差异范围 | 同上 | 落在种子差异范围内 | 明显变差：先验有贡献，写进正文，主结果改报中性运行 |
| E4b 无迭代 | C4：反馈的作用 | 1 代 40 个独立会话，没有归档 | 主运行第 5 代（40 个程序） | held-out KL，重打 | 第 5 代更低，CI 不含 0 | 迭代没用：方法改写成 best-of-N |
| E4c 无测量工具 | C4：测量的作用 | 去掉 profile、hessian、activation、group_error、solve_allocation（标明同时去了 5 样） | E4b | 同上 | E4b 更低 | 测量没用：贡献落在 "反馈 + 推理" 上 |
| `loop.start q0`（P2） | 起点选择 | 从 Q0 起步，5 代 | 主运行 | 同上 | 41 次时不差于主运行 | 起点 BF16 浪费了评测：主张改用 q0 起点 |
| 自身轨迹 vs 通用语料校准（P2） | "self" 的第二条腿 | 用 C4 校准 GPTQ，Q0 和最终配置各打一次分 | 自校准 | held-out KL | 自校准更低 | 写进 Limitations |

**注**：E4b 检验的是反馈有没有用，不是 "推理是否胜过爬山"。后者只由 C1 的 B5、B6 对照回答。

### 3.5 种子、规模与覆盖

- SelfQuant 3 次运行（41 次评测）；搜索 baseline 各 3 个种子。
- 2 个预算：W4 主结果，W3 放 5.x 节。
- 1 个模型族。这是已知局限：同类论文（QDA、AutoQS）在多个模型上验证过，但本文的单次运行成本太高，写进 Limitations。
- 自然语言评测：MATH-500、AIME24/25（数学），GPQA-Diamond（科学推理），IFEval（指令遵循）。
- 6 个模型：BF16、Q0\*、SelfQuant、最好的 blind、最好的搜索，以及 W3 下的 SelfQuant 和 Q0。

### 3.6 验收标准（预先注册）

**方法由哪个 prompt 定义**：方法用原 prompt，完整内容公开在附录。S1 按 **2 次方法运行**（主运行和 E4a-1）来写。E4a-3 是第三个种子，做出来了就并入 S1。E4a-2 用中性 prompt，作为 prompt 先验的消融。

**δ（"相当"的边界）**：δ = min(4%, max(2%, 方法各次运行之间 held-out KL 的最大相对差))。
- 定 δ 的时间：E4a-1 完成后立刻写进 `delta.json`（带时间戳）。B1–B4 可以先导出、先在挑选集上打分，但**held-out 打分必须等 δ 写下之后才开始**。
- 运行间差异超过 4% 时，S2 直接判失败。

- **S1-A（上限主张）**：在 held-out (i) 上，每次方法运行（41 次评测，3 次重打取均值）都低于 B1–B4 中最好的一个，也低于 B5、B6 的每一个种子，并且每次运行对最好 blind 的配对 CI 都不含 0。成立时写 "beats every blind fixed-code allocator and every search seed"。
- **S1-B（默认主张，有下限，单侧）**：每次方法运行都低于 Q0（CI 不含 0），并且**不比 B4 差 δ 以上**，即 (KL_SelfQuant − KL_B4)/KL_B4 ≤ δ。成立时写 "matches, within δ, the strongest fixed-code allocator built from the same measurements"。不写 "优于搜索"。
- **S1-S（对搜索，单独判定）**：每次方法运行都低于 B5、B6 的种子均值，配对 CI 不含 0。成立才写 "beats search at equal evaluations"，不成立就报打平或输。
- **低于下限时**（B4 比每次方法运行都低 δ 以上）：主张改成 "the model rediscovered the ingredients of a standard knapsack (Hessian proxy, group-size lever) from feedback, but a human-written allocator with the same measurements is better"。这时要重新评估是否投 ACL 主会，可以改投 Findings，定位为分析型论文。这一项需要用户决定。
- **S2（prompt 与种子）**：方法各次运行都比 Q0 低至少 8%；E4a-2 与方法运行均值之差 ≤ δ。
- **S3（领域外 KL）**：SelfQuant 在 (ii) 上低于 Q0，配对 CI 不含 0。
- **S4（准确率非劣）**：
  - 每个数据集的边界 m = 该数据集上实测 BF16−Q0 差距的一半；差距不到 1 分的数据集只做描述性报告。
  - 判定：每个数据集上 SelfQuant − Q0 的 95% 配对 CI 下界 > −m。
  - 每题样本数：AIME24/25 16 次，MATH-500 4 次，GPQA-Diamond 8 次，IFEval 1 次（greedy）。
  - 各数据集分开报，不合并。另报翻转率、截断率和平均输出长度。
  - **无法下结论的情况**：W4 下 AIME 的配对 CI 半宽约 2 分，大于 m≈1.5，所以可能既证明不了非劣、也证明不了劣。这时 paper 写 "accuracy differences at W4 are within the evaluation noise (CI reported); the confirmatory accuracy comparison is at W3"，准确率的结论交给 W3（E4d）。
- **S5（消融）**：E4b、E4c 各自对照组的配对 CI 不含 0。
- **Q0\* 的处理**：若调参后的 Q0\* 比 Q0 低出噪声以上（>0.5%），就用 Q0\* 的 GPTQ 设置把 SelfQuant 的最终配置和 B1–B5 的最好配置全部重新量化再打分（6 次评测加一次缓存重建），所有方法用同一个后端比较；否则 Q0\* 只作为敏感性行。

### 3.7 预期结果与已知风险

- **已有结果**：主运行在挑选集上比 Q0 低 13.0% [−14.1, −11.9]；split-half 的未见一半上低 12.9%。
- **最可能的风险**：B4 和 SelfQuant 打平，因为模型自己的最终程序本质上就是 B4 加实测系数。所以默认按主线 B 写。
- 第一版 E2 里 tool_random 在 41 次评测时 −4.8%（起点不公平）。重新跑的 B6 可能更强，要做好 "SelfQuant 只略好于 B6" 的准备。

### 3.8 本轮改动

| 改动 | 回应的质疑 |
|---|---|
| 报告集改成 held-out 加领域外 | AC F2；R2 C1 |
| 主比较定在 41 次评测 × 3 次运行 | AC F2、I6 |
| baseline 分 blind 和 distilled，新增 B4；B5 改成多级选择 EvoPress-style，3 个种子 | AC F1、I4；R2 W3；R3 W1 |
| 准确率改为预先注册的非劣性检验，加 MATH-500，加两项非数学自然语言任务 | AC I5；R2 W1/W7；ARR 范围要求 |
| 消融逐个注明只改一个变量，E4a 拆成两次 | R2 对 E4a 的评论 |
| 成本表计入 group_error 的 GPU 时间 | AC I9 |
| 没采纳：编辑器身份对照（M3a），列为待用户决定；AMQ 降为 P2（理由见 §3.3） | — |

### 3.9 第 1 轮补充修改（回应 AC 第 2 轮 N1–N5）

| 改动 | 回应 |
|---|---|
| S1 拆成 S1-A、S1-B、S1-S，δ 事先由种子差异定出，写明低于下限时的退路 | N1 |
| Q0\* 若有提升，所有方法统一后端重新量化，否则只作敏感性行 | N2 |
| B5 的粗筛先检验 16 条与 256 条的秩相关；子集只从挑选集抽；按实测墙钟算 GPU 时间；不可行时退回无粗筛版本 | N3 |
| 非劣边界按数据集分别定（实测 BF16−Q0 差距的一半），各集分开报；写明每题样本数；GPQA 和 IFEval 用同一规则 | N4 |
| 第 1 周重排（见 §4） | N5 |
| 写明方法由原 prompt 定义；B4 加全动作空间点并标明限定空间对 baseline 有利；AMQ 理由写进正文；修改自校准措辞 | Minor |

## 4. 时间表（4 周，一台 8×H20，假设与 Paper B 错开使用）

**第 1 周**
1. 第 1 天：KL 批次计时。CPU 上做三件事：16 条 vs 256 条的秩相关，查 AIME 的 AWQ 行是怎么评的，从日志重建 group_error 的 GPU 时间。
2. E3：生成 768 条新轨迹。
3. 修 `allocation.py`，建多 group size 测量表，跑 B1–B4、distilled ② 和 Q0\*。
4. 启动 E4a-1。它结束后立刻写 `delta.json`，然后才对 B1–B4 做 held-out 打分。
5. 在两次运行之间的空档里，先评已经有的模型（BF16、Q0、主运行第 5 代）× 4 个数据集，把准确率的噪声和各集的 BF16−Q0 差距提前测出来。
6. 写作同步进行：换 ACL 模板，按 M1 收窄表述，加 Limitations，完整 prompt 放附录，更新 arXiv v2。

**第 2 周**
- tool_random（B6）3 个种子，跑到 41 次。
- EvoPress-style（B5）3 个种子，加一个 GPU 小时对齐的种子。
- E4a-2。
- 算力允许时做 E4a-3。

**第 3 周**
- E4b、E4c、E4d（W3）。
- E2b 统一重打。

**第 4 周**
- 补完剩余模型的准确率评测（最好的 blind、最好的搜索、W3 下的 SelfQuant 和 Q0）。
- 吞吐量。
- 写作、CI、arXiv v2 定稿。
- 有余力再做 P2。

**算力上的风险**：第 6 代用了 13.5 h；真实 GPU 路径还没跑过；Paper B 也要用这台服务器。这三点都可能让第 3–4 周的实验做不完。到时按这个顺序砍：E4c → E4a-3 → E4d。E4d 放在最后砍，因为 W3 是准确率唯一能得出确定结论的地方。

### 3.10 第 1 轮补充修改（回应 AC 第 3 轮 R1、R2）

| 改动 | 回应 |
|---|---|
| δ 设上限 4%，超限时 S2 失败；δ 写入 delta.json 之后才做 B1–B4 的 held-out 打分；S1 按 2 次运行写 | R1 |
| 已有模型的准确率评测提前到第 1–2 周；砍的顺序改为 E4c → E4a-3 → E4d；S4 加上 "无法下结论" 的情况及对应写法 | R2 |
| S1-B 改成单侧；E4a-2 注明 prompt 和种子同时变了 | Minor |

## 阶段 4 第 1 轮复审结论（全新审稿人，Fable 5.2）

三部分都还没达到投稿级别，没有致命问题。审稿人估计：照本稿执行，Soundness 3、Overall 3（Findings）；修好 Me-1 和 E-1–E-4 且 S1-B 成立后，可到 3.5。

**Motivation**
- M-1：E1 的证据和 B4 打平的预期相矛盾。
- M-2：RQ 承诺得太多。
- M-3：AutoQS 用的模型不一定比目标模型 "更强"。
- M-4：ASQ 没读。

**Method**
- Me-1：方法由哪个 prompt 定义，前后矛盾。
- Me-2：漏了 Fan、BaseRSI、SelfWrite 这几篇同期工作。
- Me-3："非平凡" 没有定义。

**Experiment**
- E-1：只按评测次数对齐，没有按算力对齐。
- E-2：方法只有 2 次运行。
- E-3：S5 没把运行间方差算进去。
- E-4：W3 被列为可砍。
- E-5：没跑已发表的分配器。
- E-6：只有一个模型。

处理见 `revision_round2.md` §5。
