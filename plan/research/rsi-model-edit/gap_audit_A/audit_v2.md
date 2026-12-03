# Paper A（SelfQuant）审计 v2：合并 R1–R3 后（2026-12-02）

目标：ACL 2027，ARR 最后提交日 2027 年 1 月（约 4 周）。算力：一台 8×H20。

三位独立审稿人给的分数：

| | Soundness | Excitement | Overall | 侧重 |
|---|---|---|---|---|
| R1 | 2 | 2.5 | 2 | 方法 |
| R2 | 2.5 | 3 | 2.5（计划做完且结果有利时 3） | 实验 |
| R3 | 2 | 2.5 | 2 | 最接近工作的作者 |

三人都提出的问题：
1. tool-only 背包是稻草人，缺一个固定代码写的强背包 baseline；
2. 缺同预算的搜索对照；
3. AIME 的说法证据不足；
4. 3.88 bit、确定性、"Q0 从不给到循环" 这三处与事实或代码矛盾；
5. 只有一次运行；
6. 没有 Limitations 节；
7. 评测只有数学。

## A. 问题与调整表

### A1. 方法、表述与 claim

| 编号 | 位置 | 审稿人质疑 | 依据 | 严重度 | 调整 | 类型 | 消除质疑的标准 | 不利时的退路 |
|---|---|---|---|---|---|---|---|---|
| M1 | abstract、intro、results、conclusion | "fewer bits (3.88)"、"KL falls in every generation"、"D deterministic"、"most accurate on both sets"、"using only itself" 与事实矛盾 | E1 中 run_final 和 Q0 都是 4.156 bit；第 8、9 代没有接受；重打相差 0.25%；AIME 只高 0.84 分且无 CI（R1 W4/W6，R2 W6，R3 W7） | 致命 | 改用 10 代重打值；bit 报含 scale 的数；删掉 "every generation"；确定性改为 "近似确定，重打差异 ≤0.3%"；AIME 改为 "not worse than GPTQ" 并给出配对 CI；结论句收窄 | 收窄 claim | 文中每个数字都能对上 E0/E1/E2b | 无需退路 |
| M2 | method "Why start from BF16"、"never given to the loop" | prompt 里 schema 示例的 default 正好是 Q0，另有分配示例和人写的可加性先验；求解器还内置了 [pilot] group size 系数 | `prompts.py` SYSTEM_BODY；`base.yaml:149`；`allocation.py` 的 DEFAULT_GS_FACTOR（R1 W1，R3 W3） | 致命 | 主结果由中性 prompt 的运行支撑，或者在正文明说 prompt 内容；完整 prompt 放附录；"never given" 改为 "not given as a starting point or score" | 补实验 + 补写 | 中性 prompt 运行在 41 次评测时与主运行相差 ≤ 约 3%，且仍低于 Q0 至少 8% | 写成 "prompt 先验有贡献"，主结果改用中性运行 |
| M3 | intro、贡献 1、related work | "self" 只是名义上的：没有任何变量改变编辑器身份；而且决策者是 BF16 模型，不是被压缩的模型 | R3 W2，R1 comments | 重要 | 二选一（需用户决定，见 D 节）：(a) 加编辑器身份对照：`loop.editor=current`（配置 `A_math_kl_8x1_g3_current.yaml` 已有），或同族更小的模型当编辑器；(b) 不加对照，claim 收窄为 "sufficiency: no stronger model is needed"，不声称 self 比别人好 | 补实验或收窄 | (a) 有数字说明身份或能力的影响；(b) 文中不出现 "self helps" 的暗示 | 选 (b) |
| M4 | method 和 results | 零样本时模型不如均匀默认（第 1 代 8/8 都比 Q0 差），第 2 代才追平；"比第 1 代低 26.5%" 是从自己挖的坑算起 | E0（R1 W7，R3 W6） | 重要 | 主效应只报相对 Q0 的数字；起点选择要有依据：加 `loop.start q0` 消融，或在 Limitations 里说明 | 收窄 + 可选实验 | 正文主数字都是相对 Q0 的 | — |
| M5 | Discussion "Who makes the decisions" | 只有断言 | R1 W2，R2 C1 | 致命，由 X1/X2 解决 | 用 X1/X2 的结果替换断言，并给出三层分工的数字 | 补实验 | 见 X1/X2 | 见 X1/X2 |
| M6 | 格式 | 没有 Limitations 节（ARR 必需），不是 ACL 模板，没有匿名，没有 Responsible NLP checklist，没有代码发布声明 | `main.tex`（R1 W12，R3 W10） | 致命（会被直接拒稿） | 换 ACL 模板，8 页正文，加 Limitations 和 Ethics 节、checklist、匿名代码链接 | 补写 | 格式检查通过 | — |
| M7 | method 的 Self-measurement | profile 表是在 64 条 ≤512 token 的文本上做 RTN 测出来的，正文没写；求解器的 gs 系数是人设的 | `base.yaml` 中 profile_max_len 512、profile_contexts 64（R1） | 次要 | 补写 | 补写 | — | — |
| M8 | results 的 AWQ-lite 行 | AWQ-lite 没有 packed 形式，E1 用 fake-quant，且 scale 略超预算；表注却说所有 baseline 都是 packed | `make_configs.py:13-16`（R1 W8，R3）。AIME 的 AWQ 行是怎么评的，需核实 | 重要 | 核实后改表注，或移到附录；改名，避免冒用 AWQ 之名 | 补写 | 表注与事实一致 | 删掉这一行 |
| M9 | novelty | 组件都有先例：循环是 EvoPress 式 (1+λ)；在 W4 上调 group size 是 AutoQS；KL 信号是 QDA；读表分配 bit 是 APQF | R3 的差分表 | 重要 | 贡献写成 "setting + 在这个设定下的系统证据"；组件都标明继承自哪里；只把 "联合空间 + packed 合法性 + 编辑器是被压缩模型本身" 写成差异 | 改写 | R3 式的差分在 related work 里写清 | — |
| M10 | 并行投稿 | SelfWrite（2611.29513，作者重叠，循环骨架相同）也投 ARR；arXiv v1（2611.40586）的说法和新版本不一致 | ARR 对重叠作者未发表工作的规定（R3 W10） | 重要 | 以第三人称引用 SelfWrite 并划清界限；投稿前把 arXiv 更新到 v2，和投稿版一致 | 补写 | — | — |

### A2. 实验设计

| 编号 | 位置 | 审稿人质疑 | 依据 | 严重度 | 调整 | 类型 | 消除标准 | 退路 |
|---|---|---|---|---|---|---|---|---|
| X1 | 缺 baseline | 一次性的背包是稻草人：只允许 g128 且允许 2 bit；没有固定代码写的 {3,4}×{32,64,128} GPTQ-Hessian 背包，也没有简单启发式网格 | `allocation.py` 中 group_sizes 默认 [128]；最终配置 46% 用 g32/g64；模型在第 3–7 代自己写的就是这个背包（三位审稿人都提了） | 致命 | 新增 4 个固定代码 baseline（CPU 生成 + 1 批 KL）：① Hessian 背包，{3,4} bit × {32,64,128}，默认 gs 系数；② 同上，但用在少数模块上实测的 gs 系数（照模型的做法）；③ profile 背包，同一动作空间；④ 启发式网格 "前 k 层 MLP 用 3 bit，其余 W4 的 g32/g64 填满预算"，k ∈ {4,8,12,16}，取 KL 最好的（网格本身计入评测次数）。另需核实 `damage_lookup` 是否忽略 group size（R2） | 补实验 | 重打后 SelfQuant 比最好的固定代码 baseline 低 ≥3%，且配对 CI 不含 0 | 退路 B：贡献改为 "模型从反馈中发现了配方（group size 杠杆 + 早层 3 bit），并写进可读的程序和 note；人在知道配方后可以用固定代码复现"。主张从 "比算法强" 退到 "不需要人设计配方" |
| X2 | E2 | 同预算搜索对照不足：evo 每次只改 1–4 个单元一档，变化接近噪声；单种子；没有按算力对齐 | `_ctx.py` 中的 mutate；第一版 E2 的 tool_random 41 次时 −4.8%（R2 W3/W4，R1 W2，R3 W1） | 致命 | E2 从 Q0 出发（已在跑）；evo 和 tool_random 各补 2 个种子；加一个 proxy-informed evo（变异时按 Hessian 表加权）；记录每批 KL 的耗时，画 "最优 KL vs GPU 小时" 曲线，其中 evo 加跑到与 SelfQuant 相同的 GPU 小时 | 补实验 | 41 和 81 次评测时，SelfQuant 都低于所有搜索 3 个种子的均值，配对 CI 不含 0；同 GPU 小时下标明谁赢 | 若同评测次数时赢、同算力时输：主张收窄为 "评测次数上的样本效率"（评测昂贵时有意义），并在 Limitations 里写明编辑器成本 |
| X3 | 运行次数 | 只有一次运行；E4a 同时改了 prompt 和种子 | R2 W5，R2 的 E4a 评论 | 重要 | E4a 拆成两次 5 代运行：E4a-1 原 prompt 换种子，E4a-2 中性 prompt | 改实验设计 | 两次运行在 41 次评测时都低于 Q0 至少 8%，与主运行相差 ≤ 约 3% | 报均值和范围，写明方差 |
| X4 | 评测 | 只有数学（60 题），ACL 的范围要求自然语言评测；早层 3 bit 可能伤到非数学能力 | ARR 指南（R2 W7，R1 W9，R3 W10） | 重要（ACL 要求下接近致命） | 5 个模型（BF16、Q0、SelfQuant 第 10 代、最好的非 LLM 方法、E4a-2 最终模型）× {AIME24/25、GPQA-Diamond、IFEval、MGSM 或 MMLU-ProX 这类多语言集}，全部给配对 bootstrap；另用 M0 自写的通用对话和代码轨迹各 256 条做领域外 KL | 补实验 | 领域外 KL 的排序与数学一致；准确率不差于 GPTQ（CI 包含或高于 0） | 若领域外变差：写成 "自参照目标的领域特异性" 这一发现，claim 收窄到推理领域 |
| X5 | 只有一个预算 | W4 几乎没有余量 | R2、R3 | 重要 | E4d W3 升为 P1 | 补实验 | W3 下相对 Q0 的 KL 差距更大，准确率差异可测 | 放附录 |
| X6 | 消融 | 迭代、工具、note 的作用都没有证据 | R2 W8 | 重要 | E4b 无迭代；E4c 无工具；可选 E4e：归档隐藏 note，只留配置和分数（检验语言化假设的作用，这是 ACL 角度） | 补实验 | E4b 重打后与第 5 代的差距 CI 不含 0 | 迭代没用：把方法改成 best-of-N，诚实报告 |
| X7 | KL→准确率 | 只有 2 个点，可能只是领域内效应或长度效应 | R2 C3 | 次要（降级） | 不再追 KL–准确率相关；记录截断率和输出长度；把 claim 收窄 | 收窄 | — | — |
| X8 | 成本 | 没有报告 | 三位都提了 | 重要 | 成本表：编辑器 GPU 小时和 token、建表开销、KL 批次耗时；各方法都报 | 补写 | — | — |
| X9 | 分析 | "Where the bits go" 没有数据 | R3 W8 | 重要 | 用 E0 的配置分布、谱系和 note；核实 note 里的假设（如 "hessian misranks at the margin"） | 补写 | — | — |
| X10 | E5 分配 | 第 1 代、第 3 代、solver_default 的 AIME 点没价值 | R2 | 次要 | 砍掉，算力转给 X4 | 改实验设计 | — | — |

## B. 模拟审稿意见（ARR 格式，当前状态）

**Summary**
冻结的 Qwen3.8-27B 在 W4 g128 的字节预算内为自己写混合精度量化程序，用自身推理轨迹上的 KL 挑选。10 代后比均匀 GPTQ 低 13% KL；AIME 上与 GPTQ 相当。

**Strengths**
- 设定干净：字节精确，真实 packed checkpoint，每个候选都从原权重重新量化。
- KL 提升在挑选集上统计稳健，有 bootstrap 和 split-half。
- 作者自查透明。
- 程序可读，谱系分析有信息量。

**Weaknesses**
1. 一次性的求解器是稻草人，缺强的固定代码背包（X1）。
2. 缺同预算、同算力的搜索对照（X2）。
3. prompt 里有 Q0 默认值和人写先验，与正文表述矛盾（M2）。
4. 准确率的说法证据不足，评测只有数学（M1、X4）。
5. 只有一次运行、一个预算（X3、X5）。
6. self 只是名义上的（M3）。
7. 组件都有先例（M9）。
8. 没有 Limitations 节，没有成本（M6、X8）。

**Scores**
- Soundness 2，Excitement 2.5，Overall 2（Resubmit），Confidence 4，Reproducibility 3。

**提分条件**
- W1 + W2 + W3 解决且结果有利 → Overall 3（Findings）。
- 再加 W4 + W5 + 消融 → 3.5。
- 4 分需要第二个模型或编辑器身份对照。

## C. 修改计划（4 周）

**结论：现在约 2 分（Resubmit）。最关键的三个缺口：**
1. 强的固定代码背包和同预算搜索对照；
2. 表述与事实、代码的不一致，包括 prompt 先验；
3. ACL 格式和自然语言评测的广度。

### 第 1 周（12/3–12/9）

KL 实验，不需要编辑器：
- **P0**：E2（从 Q0 出发）和 E2b；X1 的 4 个固定代码 baseline，以及核实 `damage_lookup`；evo 和 tool_random 各补 2 个种子；proxy-informed evo；KL 批次计时。
- **P1**：E3 held-out KL，加领域外 KL。

写作：
- **P0**：换 ACL 模板；按 M1 收窄表述；加 Limitations；完整 prompt 放附录。

**决策点**：X1 的结果出来后，决定主线用 A（模型 > 固定代码和搜索）还是退路 B（模型发现配方）。

### 第 2 周

编辑器运行：
- **P0**：E4a-1（原 prompt，新种子，5 代）；E4a-2（中性 prompt，5 代）。
- **P1**：E4b（无迭代，40 个会话）。

### 第 3 周

- **P1**：E4c（无工具）；E4d（W3，5 代）。
- 评测（X4）：5 个模型 × 4 个 benchmark。
- **P2**：编辑器身份对照，用户选了 (a) 才做；E4e（隐藏 note）。

### 第 4 周

- 重打，算 CI，画图，写作。
- arXiv v2 与投稿版同步。

## D. 需要用户决定

1. **self 的检验（M3）**：
   - (a) 加编辑器身份对照：editor=current，3 代，配置已有；或更小的同族模型当编辑器。
   - (b) 不加，claim 收窄为 "不需要更强的模型"。
2. **ACL 版本的主线 claim**：在 X1/X2 结果出来前先定两套写法，结果出来后选一套。
3. **算力**：需要确认一次 KL 批次的耗时，才能确定同 GPU 小时的 evo 要跑多少次评测。
