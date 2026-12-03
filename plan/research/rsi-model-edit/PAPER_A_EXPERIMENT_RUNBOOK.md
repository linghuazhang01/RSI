# Paper A 补充实验执行手册（2026-12-01 定稿，2026-12-02 按 E0–E2 结果更新）

**2026-12-02 更新**（E0–E2 已跑完）：
- 主运行现在是 10 代：第 5 代（41 次评测）KL 0.002908，第 10 代（81 次）0.002838。
- E1 重打最终配置得到 0.002845，比记录值高 0.25%；Q_0 完全一致。同一个 solver_default 打了 3 次，结果是 0.009046 / 0.009045 / 0.009039，说明非均匀配置的打分本身有噪声。最终配置是从一堆几乎打平的候选里挑出的最低值，所以记录值偏低（winner's curse）。新增 E2b：先查原因，再把每种方法的最终配置用新的评测重打 3 次，论文的对比表一律用重打值。
- 第一版 E2 从 solver_default 出发，起点比 Q_0 差近 3 倍，evo 在 41 次内爬不出来，对 baseline 不公平。E2 改为从 Q_0 出发、跑和主运行一样的 10 代；旧结果保留作起点消融。
- E2 汇总表第 0 代那一行，现在会写明每一列的起点。


本手册的目标：回答审稿人最可能问的五个问题，每个问题对应一组实验。

| 问题 | 实验 | 支撑论文哪句话 |
|---|---|---|
| 提升是不是噪声？是不是对 256 条参考文本过拟合？ | E0 bootstrap + split-half，E2b 重打，E3 held-out KL | "KL 每代下降，最终比均匀 GPTQ 低 10.9%" |
| 需要模型本身吗？固定代码或标准搜索能不能做到同样好？ | E1 两个一次性 baseline，E2 两个同评测次数的搜索 baseline，E2b 统一重打 | "模型自己的决策带来了提升" |
| 结果是不是 prompt 示例带出来的？换一次运行还成立吗？ | E0 示例重合度、E1 prompt_example，E4a 中性 prompt + 另一个编辑器种子 | 可复现性，prompt 卫生 |
| 跨代反馈有没有用？测量工具有没有用？ | E4b 40 个独立会话，E4c 去掉测量工具的 40 个会话 | 方法里的迭代和自测工具两个组件 |
| KL 的提升会不会转化成准确率？ | E5 AIME（8 次评测的分配） | "自参照信号能迁移到 held-out 准确率" |

E4d（W3 预算）是普适性检查，放在 5.x 节，不作为主结果。

## 正文的 5 个 baseline

| baseline | 类别 | 回答什么 | 实验 |
|---|---|---|---|
| 均匀 GPTQ W4 g128（Q_0） | 均匀量化 | 标准参考。RTN 和 AWQ-lite 作为参考行 | 主运行已有，E1 重打 |
| `solver_default` | 敏感度背包 | 只有工具、没有模型：编辑器自己的 `solve_allocation()` 用默认参数 | E1 |
| `solver_hessian` | Hessian 背包（类似 HAWQ，和 llama.cpp `--target-bpw` 同一类） | 领域里最常见的分配方法 | E1 |
| EvoPress 式进化搜索 | 搜索 | 同样评测次数（41 / 81 次）下，标准黑盒搜索能不能追上 | E2 |
| `tool_random` | 搜索 | 工具不变、把模型换成随机，也就是模型选参数的贡献 | E2 |

不放进正文的：
- `prompt_example`：只作 prompt 卫生检查；
- AWQ-lite 同格式那几行：放表注；
- k-quant 的人写规则：没有论文在同预算下用它当 baseline，只在 E0 统计重合度。

## 公平性（和主运行的同与不同）

**完全相同**，代码里都核对过：
- 被量化的 M_0、层缓存（`prep/` 直接共享）；
- GPTQ 校准 Hessian：第 0 代用 M_0 自生成文本算好，所以 baseline 也没有用外部数据；
- 字节预算（读同一个 `budget.json`，超预算直接拒绝；字节精确计算，含 scale）；
- packed 格式和 vLLM 参数；
- 256 条参考文本和 `ref.jsonl`；
- 每个候选 1 张卡；
- 求解器用的 `profile_table` / `hessian_table` 和编辑器工具返回的是同一份；
- 选择规则：每代最低的比当前最优低才接受；
- 评测次数：和主运行同样的代数，每代 8 个。第 5 代 41 次，第 10 代 81 次，主运行是 Q_0 加每代 8 个程序；
- 最终数字：每种方法的最终配置都在同一批里用新的评测重打 3 次（E2b），论文报重打的均值。记录值是各自搜索里的最低值，都偏低，所以不直接比较。

进化搜索的档位是编辑器能选的全部 (bit, group size) 组合，量化器是 GPTQ。E1 先重打 Q_0 和最终配置，直接检验两边的测量一致。

**不同之处，都偏向 baseline**，论文里写明即可：
- 搜索 baseline 从 Q_0（均匀 W4 g128 GPTQ）出发，和 EvoPress 一样，并一直把它当退路。主运行第 1 代的 incumbent 是 BF16（`loop.start bf16`），Q_0 只是参考行，不能当退路。
  - 第一版从 `solver_default` 出发（`e2_evo_s0` / `e2_toolrand_s0`），起点 0.009045，evo 41 次后还在 0.008902。这组结果保留作起点消融，放附录。
- 搜索 baseline 每代 8 个候选都有效。主运行的会话可能写出无效、超预算或重复的配置，实际评测次数不到 40，具体数字见 E0 的成本部分。
- 两边都只跑一个种子。SelfQuant 有 E4a 作为第二次运行。

---

## 0. 准备

**代码**：`edit_code/extra/` 是新目录；另外改了 `edit_code/problem.py`、`prompts.py`、`run.py`、`mock.py`，新增 4 个运行配置。都没提交，先把它们同步到服务器。

- 不设新选项时，原有运行的行为完全不变。
- `mock.py` 的改动只影响 mock：给并行写注册表加了锁。

**执行脚本**：

| 脚本 | 做什么 |
|---|---|
| `edit_code/extra/run_e0.sh` | E0 |
| `edit_code/extra/run_e1.sh` | E1 |
| `edit_code/extra/run_e2.sh` | E2 |
| `edit_code/extra/run_rescore.sh` | E2b |

**变量**：默认值如下，用环境变量可以覆盖。

- `PY=~/venvs/rsi-gpu/bin/python`
- `R=experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed`
- `GPUS=0,1,2,3,4,5,6,7`

**注意事项**：
- 带 GPU 的脚本会先检查 8 张卡是否空闲，有其他进程就直接退出。
- 都能断点续跑：重跑同一个脚本，已经打过分的配置从 `evals.jsonl` 读出。
- 每个脚本最后都会写一份汇总 md。

这些都在本机用 mock 端到端跑过，真实 GPU 路径没有跑过。

E3 及之后的命令还是手动执行，执行前先设好这三个变量：

```bash
export PY=~/venvs/rsi-gpu/bin/python
export R=experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed
export GPUS=0,1,2,3,4,5,6,7
```

---

## E0. 现有运行的分析（只用 CPU，几分钟，先做）

```bash
edit_code/extra/run_e0.sh
```

可选：已有 AIME 逐题结果的话，同时给出置信区间。目录里要有 `aime24.jsonl` / `aime25.jsonl`，每行包含 id 和 sample_scores。

```bash
AIME_REFS="selfquant=<gen5 目录> gptq=<GPTQ 目录> bf16=<BF16 目录> rtn=<RTN 目录> awq=<AWQ 目录>" edit_code/extra/run_e0.sh
```

输出在 `$R/extra/analysis/report.md`，内容如下：
1. 每代相对 Q_0 的 KL 变化和 95% bootstrap 区间。
2. split-half 选择偏差检查：在没参与选择的那一半文本上，提升还剩多少；以及候选在两半之间的 Spearman 排序一致性。
3. 最终配置的 bit 分布，以及和 `solver_default` 相同的比例。
4. 和 prompt 示例的重合度，以及和 llama.cpp k-quant 规则的重合度（带随机水平）。
5. 工具调用情况。
6. 成本，包括实际 KL 评测次数。
7. 被接受候选的谱系。

---

## E1. 一次性 baseline 和参考行（只打 KL，一批 packed + 一批 dequant）

```bash
edit_code/extra/run_e1.sh
```

| 配置 | 含义 |
|---|---|
| `uniform_gptq_w4g128` | Q_0 重打，应复现主运行的 Q_0（0.003263） |
| `run_final` | 最终配置重打。主运行现在 10 代，记录值 0.002838；重打可能略高，原因见 E2b |
| `uniform_rtn_w4g128` | RTN 参考行 |
| `solver_default` | **baseline**：敏感度背包。最关键的一个数 |
| `solver_hessian` | **baseline**：Hessian 背包 |
| `prompt_example` | prompt 卫生检查，不算 baseline |
| dequant：AWQ-lite / GPTQ / RTN | AWQ-lite 没有 packed 形式，所以在同一种 fake-quant 格式下比较，放表注 |

汇总在 `$R/extra/e1_summary.md`，里面有复现检查、两张表，以及 `solver_default` 和 SelfQuant 谁低。

**结果判读：**
- **`solver_default` 明显高于 SelfQuant**：模型的决策比固定代码好。（实际结果：0.009046，比 Q_0 还差 177%。）
- **`solver_default` ≤ SelfQuant**：主要功劳在工具上，论文的讲法要改。**先停下来商量**，再决定要不要跑 E2。
- 复现检查：Q_0 应完全一致，不一致就先查环境。最终配置重打偏高 0.1% 以上时标 `DIFFERS`，这在意料之中（winner's curse），用 E2b 处理，不必停下。

---

## E2. 同样评测次数的搜索 baseline（从 Q_0 出发，每种 10 批）

```bash
edit_code/extra/run_e2.sh
```

两种搜索顺序执行；只想跑其中一种，就加参数 `evo` 或 `tool_random`。

- **起点**：Q_0（均匀 W4 g128 GPTQ），和 EvoPress 原文一样。Q_0 是第 0 代的第 1 次评测，之后一直作为退路。
- **代数**：默认和主运行相同（`GENS` 自动取主运行的代数，现在是 10）。共 1 + 10 × 8 = 81 次评测；`best_gen05.json` 是 41 次时的结果，`best_gen10.json` 是 81 次时的结果。
- **evo**：EvoPress 式变异（Sieberling et al., ICML'25）。每个孩子把 1–4 个随机单元升一档，再随机降其他单元，直到放回预算。
  - 档位是编辑器能选的所有 packed (bit, group size) 组合，加 BF16，按大小排序。
  - 单元是模块组；packed 下 qk+v、gdn_qkv+gdn_z 绑在一起。
- **tool_random**：编辑器可用的同一个 `solve_allocation`，参数随机取：量化器、group size、允许的 bit、1–4 个随机权重。
- 输出目录：`$R/extra/e2_evo_q0_s0/`、`$R/extra/e2_toolrand_q0_s0/`。汇总在 `$R/extra/e2_summary.md`：
  - 主表是从 Q_0 出发的两种搜索和 SelfQuant 的每代 KL，第 0 行写明各列的起点（SelfQuant 是 BF16）；
  - 第 5 代和第 10 代两个同评测次数的比较；
  - 附表是第一版从 solver_default 出发的结果（起点消融）。
- `START=solver_default edit_code/extra/run_e2.sh` 可以复现第一版，输出到原来的 `e2_evo_s0` / `e2_toolrand_s0`。
- 论文里画一张图：横轴是 KL 评测次数，纵轴是当前最优 KL，三条线是 SelfQuant、evo、tool_random，再加一条 Q_0 横线。
- 我们是在同一个循环里复现 EvoPress 的变异算子，不是跑它的官方代码。原因是官方代码用外部校准数据、按层分档，而且没有我们的 packed 格式。论文里写成 "EvoPress-style"。

**结果判读**（用 E2b 的重打值，不用 e2_summary 的记录值）：
- 两种搜索在同评测次数下的区间都在 SelfQuant 之上：可以写"同样评测次数下，模型比标准搜索更会搜"。
- 有一种更低，或区间包含 0：不写"更好"，改为强调这是"无外部帮助"的新设定，而且模型的程序是可读的。

---

## E2b. 复现原因和最终配置的统一重打（1 次导出 + 3 批）

```bash
edit_code/extra/run_rescore.sh
```

E2 跑完后执行。分两步：

1. **`repro_check.py`**，查 run_final 重打偏高 0.25% 的原因，输出 `$R/extra/repro/report.md`：
   - **配置**：用今天的代码把记录下来的配置规范化，hash 和主运行记录的是否一致。不一致说明代码改动后，重打的已经不是同一个配置。
   - **逐条文本**：所有被打过不止一次的配置（Q_0、最终配置、solver_default，以及从 Q_0 出发的搜索起点），逐条对比 KL，报告有多少条变了、变化多大。
   - **权重**：从同一份层缓存重新导出最终配置，和主运行的 `gen_10/model` 逐个张量比较。导出的临时目录用完就删。
   - **选择情况**：主运行里有多少候选落在最终配置的噪声范围内。
   - 最后给出结论：配置变了、权重变了，或者两者都一样、差异来自 KL 测量本身。我预期是最后一种，那么记录值偏低就是 winner's curse。
2. **统一重打**：下面 8 个配置在新的输出目录里各打 3 次（`rescore_r1..r3`，不读任何缓存），每次 8 个配置同一批。汇总在 `$R/extra/rescore_summary.md`。
   - Q_0；
   - SelfQuant 第 5 代、第 10 代的 incumbent；
   - solver_default；
   - evo 和 tool_random（从 Q_0 出发）第 5 代、第 10 代的最优解。

`rescore_summary.md` 里每个配置都有：记录值、3 次重打的均值 ± 标准差、记录值比均值低多少、相对 Q_0 的配对 bootstrap 区间。另有同评测次数（41 次、81 次）下 SelfQuant 和两种搜索的配对比较。**论文的对比表用这里的数字。**

---

## E3. 报告集：三份 KL 集，每代都打分（2026-12-03 更新）

**三份报告集**（只用来报告，从不参与挑选，编辑器也看不到）：

| 名字 | 题库 | 内容 |
|---|---|---|
| `heldout_math` | `simple_math_pool`，即 DAPO-Math | 256 道新题，和 KL 集、400 条校准文本都不重合 |
| `ood_code` | `simple_code_pool`，即 TACO-verified | 256 道代码题 |
| `ood_instruction_following` | `simple_instruction_following_pool`，即 RLVR-IFEval | 256 条带格式约束的指令 |

- 每题由 M_0 用与 KL 集相同的设置写 1 条答案，换一个采样种子。
- 打分指标与挑选用的一样：逐条轨迹在回答位置上取平均，再对轨迹取平均，即 top-20 KL。

**1. 在主运行上生成三份集合**（3 次 M_0 生成，都写到 `$R/report_sets/`）

```bash
$PY -I edit_code/extra/heldout_traces.py --run-dir $R --gpus $GPUS
```

```bash
$PY -I edit_code/extra/heldout_traces.py --run-dir $R --gpus $GPUS --pool simple_code_pool
```

```bash
$PY -I edit_code/extra/heldout_traces.py --run-dir $R --gpus $GPUS --pool simple_instruction_following_pool
```

**2. 已跑完的主运行**：给 Q_0 和每一代的 incumbent 补打分。每个配置只起一次服务，三份集合一起读。结果写到 `$R/report_kl/`，并在终端打印一张表。

```bash
$PY -I edit_code/extra/report_run.py --run-dir $R --gpus $GPUS
```

**3. 新运行**（N1–N3、W3、E4b 等）：启动时多加一个 `--config plan/configs/run/A_report_sets.yaml`。
- 每代结束后自动给 incumbent 打分；Q_0 在第 1 代打一次。结果写到 `<run>/report_kl/{q0,gen_XX}.json` 和 `summary.json`。
- 用 `clone_gen0.py` 克隆出来的运行会连同 `report_sets/` 一起链接过去，所以先做第 1 步，再克隆。
- 缺少集合时，循环会在开始一代之前报错，不会白跑。

**4. baseline 的最终配置**：用 `score_configs.py --kl-dir $R/report_sets/<name>` 在三份集合上各打一次。

```bash
for S in heldout_math ood_code ood_instruction_following; do
  $PY -I edit_code/extra/score_configs.py --run-dir $R --gpus $GPUS --name e3_$S --kl-dir $R/report_sets/$S \
      --configs $R/extra/configs/picks $R/extra/configs/packed/solver_hessian.json
done
```

**结果判读**：在三份集合上，SelfQuant 都应低于 Q_0，各配置的排序应和挑选集一致。这样才能写"KL 的提升不依赖挑选用的 256 条，也不只在数学上成立"。

---

## E4. 编辑器运行（每个都要先克隆第 0 代，跳过参考文本、校准和缓存）

克隆的作用：第 0 代复用主运行的抽样、256 条参考文本、校准答案、层缓存和预算，所以新运行和主运行只差配置里改动的那一项。

- `prep/` 以符号链接的方式共享，两个运行不要同时跑。
- 新运行的 run id 是 `A_math_s42_single_simple_<tag>`。

### E4a. 中性 prompt + 另一个编辑器种子（必做，和主运行一样 5 代）

```bash
$PY -I edit_code/extra/clone_gen0.py --src $R --dst experiment_records/A_math_s42_single_simple_kl_8x1_g5_neutral
./launch.sh --hw h20 --paper A --domains math --gens 5 --gpus $GPUS \
    --config plan/configs/run/A_math_kl_8x1_g5_frozen_packed.yaml \
    --config plan/configs/run/A_math_kl_8x1_g5_neutral.yaml --tag kl_8x1_g5_neutral
```

- **prompt 改动**：
  - 配置格式里的示例值换成占位符。原来示例的 default 正好是均匀 W4 g128 GPTQ，也就是预算本身的参考配置。
  - note 示例不再写具体分配。
  - 去掉"≥3.5 bit 时敏感度大致可加"这条先验。
- 编辑器采样种子加了 100000 的偏移。
- 这一个运行同时充当 prompt 卫生对照和第二次独立运行。论文报告两次运行的每代 KL，以及均值和范围。
- 跑完对它也执行一次 E0：

```bash
$PY -I edit_code/extra/analyze_run.py --run-dir experiment_records/A_math_s42_single_simple_kl_8x1_g5_neutral
```

### E4b. 不迭代：1 代 40 个独立会话（建议做）

```bash
$PY -I edit_code/extra/clone_gen0.py --src $R --dst experiment_records/A_math_s42_single_simple_kl_40x1_g1_noiter
./launch.sh --hw h20 --paper A --domains math --gens 1 --gpus $GPUS \
    --config plan/configs/run/A_math_kl_8x1_g5_frozen_packed.yaml \
    --config plan/configs/run/A_math_kl_40x1_g1_noiter.yaml --tag kl_40x1_g1_noiter
```

- 程序数和主运行一样是 40 个，但会话之间没有归档、没有反馈。
- 用这次的 best-of-40 和主运行第 5 代（同样 40 个程序，记录值 0.002908）比，差距就是"跨代反馈"的贡献。两边都要重打后再比：把两个配置放进同一批，用 `score_configs.py` 各打 3 次。
- 成本：1 个编辑器阶段（40 个会话在 TP8 编辑器上并发，比主运行的一代略长）加 5 批 KL 评测。

### E4c. 去掉测量工具：1 代 40 个独立会话（可选，和 E4b 配对）

```bash
$PY -I edit_code/extra/clone_gen0.py --src $R --dst experiment_records/A_math_s42_single_simple_kl_40x1_g1_notools
./launch.sh --hw h20 --paper A --domains math --gens 1 --gpus $GPUS \
    --config plan/configs/run/A_math_kl_8x1_g5_frozen_packed.yaml \
    --config plan/configs/run/A_math_kl_40x1_g1_notools.yaml --tag kl_40x1_g1_notools
```

- 编辑器只保留 `model_info`、`bytes`、`bytes_table` 和 `run_python`。
- 去掉的工具：profile、hessian、activation、group_error、solve_allocation。prompt 里描述这些工具的行也一起删掉。
- 用它的 best-of-40 和 E4b 的 best-of-40 比，差距就是"测量自己的权重"的贡献，对应引言里的第 2 个障碍。

### E4d. W3 预算（可选，5 代）

```bash
$PY -I edit_code/extra/clone_gen0.py --src $R --dst experiment_records/A_math_s42_single_simple_kl_8x1_g5_w3 --new-budget
./launch.sh --hw h20 --paper A --domains math --gens 5 --gpus $GPUS \
    --config plan/configs/run/A_math_kl_8x1_g5_frozen_packed.yaml \
    --config plan/configs/run/A_math_kl_8x1_g5_w3.yaml --tag kl_8x1_g5_w3
```

- 预算改成均匀 W3 g128 GPTQ，约 14.52 GiB。packed 格式不支持 3 bit 的 in_proj_b，所以 gdn_ba 留在 4 bit。
- 第 0 代会重新算预算和 W3 的 Q_0（一次导出加一次 KL 评测）。
- 预期 W3 下均匀量化掉得更多，分配的作用更大。

---

## E5. AIME 评测（8 次，按优先级）

主运行各代的 incumbent 已经导出过，可以直接评 `$R/gen_XX/model`。其他配置先导出 checkpoint：

```bash
$PY -I edit_code/extra/score_configs.py --run-dir $R --gpus $GPUS --name export --no-score \
    --export-dir /data/selfquant_ckpt \
    --configs $R/extra/configs/picks/solver_default.json $R/extra/configs/picks/evo_gen10.json
```

导出后的 checkpoint 在 `/data/selfquant_ckpt/solver_default` 和 `/data/selfquant_ckpt/evo_gen10`（每个约 18 GB）。evo 用 81 次评测的最优解，和 SelfQuant 第 10 代同评测次数。然后逐个评测：

```bash
edit_code/extra/eval_aime.sh /data/selfquant_ckpt/evo_gen10 evo_best $GPUS
```

```bash
edit_code/extra/eval_aime.sh /data/selfquant_ckpt/solver_default solver_default $GPUS
```

```bash
edit_code/extra/eval_aime.sh $R/gen_01/model selfquant_gen1 $GPUS
```

```bash
edit_code/extra/eval_aime.sh $R/gen_03/model selfquant_gen3 $GPUS
```

中性运行最终 incumbent 的位置，用下面这条命令查：

```bash
$PY -c "import json;print(json.load(open('experiment_records/A_math_s42_single_simple_kl_8x1_g5_neutral/summary.json'))['final']['final_incumbent'])"
```

评测设置：16 个样本，温度 0.6，top-p 0.95，top-k 20，最多 32,768 个新 token，思考模式。服务端用 vLLM 数据并行，跨 8 张卡。如果之前的 AIME 数字是用别的脚本评的，就用那个脚本、同样的设置，保证同口径。

**8 次评测的建议分配：**

| 优先级 | 模型 | 目的 |
|---|---|---|
| 1 | E2 进化搜索的最优解 | 同预算下的非 LLM 搜索，准确率对比 |
| 2 | 求解器默认解 | 只有工具、没有模型时的准确率 |
| 3 | E4a 中性运行的最终模型 | 第二次运行的准确率 |
| 4 | 第 1 代 incumbent | KL 和准确率是否一致（多一个点） |
| 5 | 第 3 代 incumbent | 同上 |
| 6 | E4b 的 best-of-40 | 不迭代时的准确率 |
| 7、8 | 做了 E4d：W3 最终模型和 W3 均匀 GPTQ；没做：E2 tool_random 的最优解和第 2 代 incumbent | |

全部评完后，一次性汇总：

```bash
$PY -I edit_code/extra/aime_compare.py --ref selfquant=eval/results/aime_<gen5> gptq=<...> evo=eval/results/aime_evo_best \
    solver=eval/results/aime_solver_default gen1=eval/results/aime_selfquant_gen1 gen3=eval/results/aime_selfquant_gen3
```

把第 1、3、5 代以及 Q_0 的 KL 和准确率放在一张散点图上，就是"KL 下降对应准确率上升"的证据。现在只有 2 个点，这样能补到 4–5 个。

---

## 建议执行顺序和需要回传的结果

1. **E0**：发回 `report.md`，以及 `aime_ci.txt`（如果有）。
2. **E1**：发回 `e1_summary.md`。**先看 `solver_default` 和复现检查**，它们决定后面怎么讲、要不要跑 E2。
3. **E2**：发回 `e2_summary.md`。
4. **E2b**：发回 `repro/report.md` 和 `rescore_summary.md`。
5. **E3**：发回 `e3_heldout/scores.json`。
6. **E4a**：发回 `summary.json` 和它的 E0 报告。
7. **E4b**，然后 E4c、E4d：发回各自的 `summary.json`。
8. **E5**：发回每个模型的 `summary.json`，或者 aime_compare 的输出。

E0–E2 对应的 agent prompt 在 `PAPER_A_E0_E2_PROMPTS.md`。
