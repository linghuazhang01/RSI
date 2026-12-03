# Paper A（SelfQuant）审计草稿 v1（2026-12-02，Claude 自审，未合并 R1–R3）

## 0. 现状卡片

**目标会议与评分**
- 目标：ACL 2027，走 ARR，最后一次 ARR 提交是 2027 年 1 月（官网 dates 页）。距今约 4 周。
- 审稿表：Soundness / Excitement / Overall（4 = Conference，3 = Findings），外加 Confidence、Reproducibility。
- ARR 的范围要求：ML、效率、agent 类工作必须用自然语言评测来证明对 NLP 有用，参考文献里 CL 社区的论文要占相当比例。
- 只有正式发表满 3 个月的工作才算必须比较的工作（H12）；arXiv 预印本属于建议补充。

**问题与 motivation**
- 问题：模型能不能在没有更强模型、API、teacher 或标签的情况下量化自己？
- motivation：现有自动量化设计（QDA、CompressionBench、AutoQS）都依赖外部智能。

**方法**
- 冻结的 BF16 Qwen3.8-27B 写配置，每代 8 个会话，每个会话最多 50 轮工具调用，最后返回一个 `main(api)` 程序。
- 动作空间：368 个组，每组选 bit {2,3,4,8,16} × group size {32,64,128} × 量化器 {RTN, GPTQ}。
- 预算：W4 g128 打包后的字节数。
- 选择：在 M0 自写的 256 条推理轨迹上算 top-20 KL，取低于 incumbent 的最低者。
- 从 BF16 起步，每个候选都从原始权重重新量化。
- 工具：profile、Hessian、activation、bytes 四张表，外加 group_error 和背包求解器。

**贡献点**（introduction 末尾）
1. 设定：无外援的固定预算自我量化。
2. 方法：SelfQuant。
3. 结果：KL 每代下降，AIME 高于 RTN、GPTQ 和 AWQ-lite。

**已有实验**
- 1 个模型、1 个预算、1 次运行（现在是 10 代）、1 个 KL 集。
- AIME24/25（60 题 avg@16）上 4 个模型 + BF16。
- E0 分析，E1 一次性 baseline，E2 的第一版（起点不公平）。

**计划中的实验**：E2（从 Q0 出发）、E2b、E3、E4a–d、E5。

**paper 与运行不一致之处**（详见 M1）
- 草稿是 5 代版本，运行现在是 10 代。
- "3.88 bit" 只算了编码 bit，算上 scale 实际是 4.156，和 Q0 一样。
- 草稿说 "D deterministic"，但实测有噪声。
- arXiv v1 已经带着这些强表述公开了。

## 1. claim–证据表

| Claim | 位置 | 支撑 | 程度 | 审稿人疑问 |
|---|---|---|---|---|
| 模型能在无外援下量化自己 | abstract、intro、结论（"A model can improve its deployable self using only itself"） | 一次运行 KL −13% | 间接 | 工具、求解器、prompt 先验、动作空间、接受规则都是人写的，"only itself" 过强 |
| 自己写的决策带来了提升（"Who makes the decisions"） | Discussion | 只有断言；E1 显示 solver_default 差 177%，但它只允许 g128 | 无证据 / 稻草人 | solver 被限制在 g128，而最终配置的主要杠杆正是 group size |
| KL 每代都下降 | Results | 按接受规则构造即如此 | 构造使然 | 不是发现，第 7–10 代的下降在噪声内 |
| 比均匀 GPTQ 低 10.9%（10 代为 13%） | abstract | bootstrap 和 split-half 支持；E2b 重打待做 | 直接 | 单次运行；对一个只有 256 条的 KL 集挑选 |
| AIME 高于 GPTQ、AWQ、RTN，"on both sets"，"most accurate" | abstract、results | 80.11 vs 79.27，没有 CI | 证据不足 | 60 题，只差 0.84 分，在噪声范围内 |
| 用更少的 bit（3.88） | abstract、results | 字节相同 | 证据矛盾 | 省下的 bit 花在了 scale 上 |
| 自参照信号能迁移到 held-out 准确率 | results | 只有 2 个点 | 间接 | 需要多个点的 KL–准确率相关 |
| D 是确定的 | method 的 design choices | 实测重打有 0.25% 的差异 | 证据矛盾 | 要改文字 |
| 从 BF16 起步，让模型自己做第一次量化 | method | 第 1 代全部比 Q0 差 | 支持"自己写"，但暴露先验不行 | 零样本时模型比均匀默认还差 |
| 独立会话 + 归档让每个候选都成为证据 | method | 没有消融 | 无证据 | 需要 E4b |

## 2. 自审发现的问题（合并 R1–R3 前）

### 方法与表述

- **M1 致命：paper 与运行不一致，结论表述过强**
  - 草稿和 arXiv v1 都是 5 代版本。
  - "3.88 bit / with fewer bits" 只算了编码 bit：E1 显示 run_final 和 Q0 都是 4.156 bit，字节相同。
  - "D deterministic" 与实测重打差异不符。
  - "above GPTQ on both sets" 和 "most accurate" 没有 CI。
  - 结论句 "using only itself" 过强。
- **M2 致命："谁做决策"只有断言，tool-only 基线是稻草人**
  - `allocation.py` 默认 `group_sizes=[128]`，solver_default 和 solver_hessian 都只能用 g128。
  - 而最终配置 46% 的参数用了 g32/g64，提升主要来自 group size 杠杆和早层 3 bit。
  - 第 3–7 代模型自己写的正是"在 GPTQ Hessian 误差上做 DP + 实测的 group size 系数"。人一次就能写出这样的 baseline：用同一个求解器，放开 group size {32,64,128}、bit {3,4,8}，用 Hessian 表加默认的 gs_factor。
  - 不做这个对照，E1 的 −68% 毫无说服力。
- **M3 重要："self" 没有机制上的作用，"无外援"需要收窄**
  - 编辑器只读表格，换任何一个同等能力的 LLM 机制都一样。
  - 人写的部分很多：工具（含背包求解器和 group_error）、动作空间、接受规则，以及 prompt 里的先验（`prompts.py` 的 schema 示例 default 是 W4 g128 GPTQ，还写了 "rules 56-63 down/gate_up 8 bit" 之类的示例）。
  - 只能声称"环里没有外部模型、teacher 或标签"。
- **M4 重要：模型零样本时不如均匀默认**
  - 第 1 代 8 个候选全部比 Q0 差（+21% 到 +167%）。
  - 审稿人会说：模型的先验知识没用，提升全来自"带反馈的搜索"，LLM 只是一个昂贵的变异算子。
  - 必须用与算力对齐的搜索对照来回答。
- **M5 重要：起点不对称**
  - SelfQuant 从 BF16 起步，搜索 baseline 从 Q0 起步。现在的不对称偏向 baseline，可以接受，但要写明。
  - 还需要一个 "SelfQuant 从 Q0 起步" 的消融（`loop.start q0` 已支持），否则审稿人会问第 1–2 代是不是浪费了。
- **M6 重要：缺 Limitations 节，不是 ACL 模板**
  - 草稿用的是 article 类，没有 Limitations 节。ARR 要求 Limitations 节，缺了会被直接拒（desk reject），还要填 Responsible NLP checklist。
  - 需要改成 ACL 模板、8 页正文、匿名。
- **M7 次要：KL 定义细节**
  - top-20 下界写法沿用 QDA，缺失 token 用最小 logprob 补。
  - 需要说明噪声来源（packed kernel 的非确定性）以及 2.5e-4 量级的影响。

### 实验设计

- **X1 致命：只按评测次数对齐，没有按算力对齐**
  - 每代编辑器约 1.2 h × 8 张 H20，10 代共约 1.43 亿 prompt token；evo 只花 KL 评测的时间。
  - 需要一条 "当前最优 KL vs GPU 小时" 的曲线。按 GPU 小时对齐时 evo 能评几百个配置（批次耗时需核实）。
  - 如果 evo 用更多评测追上，主张要退到"评测次数上的样本效率"，适用于评测昂贵的场景。
- **X2 致命：缺最强的简单 baseline**：放开 group size 的背包（同 M2）。
- **X3 重要：只有一次运行、一个种子**
  - E4a 是第二次运行，但它同时改了 prompt，混了两个变量。
  - 最好再加一次原 prompt、换种子的运行，才能分开"运行间方差"和 "prompt 效应"。
- **X4 重要（ACL 特有）：只有数学评测**
  - 校准和挑选都用数学轨迹，评测只有 AIME 60 题。
  - 需要非数学的自然语言评测：GPQA-Diamond、IFEval、多语言（MGSM 或 Global-MMLU）、MMLU-Pro 子集。
  - 还需要非数学领域的 held-out KL（M0 自己写的通用对话和代码轨迹），检查有没有对数学领域过拟合。
- **X5 重要：W4 余量太小**
  - BF16 到 GPTQ 只差 2.9 分，准确率几乎分不出方法。
  - W3（E4d）应该升为 P1：它既是第二个设置，又能把分配的作用放大。
- **X6 重要：缺 QDA 等公开 checkpoint 的参考行**
  - 不当对手，但审稿人会问"自己做"和"外部前沿 agent"差多少，以及官方发布的 Qwen GPTQ/AWQ int4。
  - 需核实 HF 上是否有 Qwen3.8-27B W4A16。
- **X7 重要：KL–准确率关系只有 2 个点**：E5 能补到 5–6 个点，要报配对 bootstrap。
- **X8 重要：消融不全**
  - E4b（无迭代）、E4c（无工具）、E4a（中性 prompt）已有计划。
  - 缺"归档里有没有 note"（语言化的自我假设是否起作用），这也是 ACL 最感兴趣的语言面。
- **X9 次要：第 6 代用了 13.5 h、无效候选比例和成本**，要写进成本表。
