# Paper A 投稿实验执行手册（ACL 2027 / ARR，2026-12-03）

对应设计稿 `gap_audit_A/revision_round3.md`。判定标准已冻结在 `plan/prereg/paper_a.json`（δ=3%，中性 prompt 的 hash）。

- 每一步都是一个脚本，在服务器的仓库根目录执行，都可以断点续跑：重跑同一条命令时，已经打过分的配置会从缓存读出。
- 带 GPU 的脚本会先检查 8 张卡是否空闲。
- 这一套只在本机 mock 上端到端跑通过（下文简称 mock），**真实 GPU 路径没有跑过**。

共用变量，有默认值，用环境变量覆盖：

```bash
export PY=~/venvs/rsi-gpu/bin/python
export R=experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed
export GPUS=0,1,2,3,4,5,6,7
```

**长任务放后台**，例如：

```bash
nohup edit_code/extra/run_report_sets.sh > $R/extra_step1.out 2>&1 &
```

## 顺序

| 步 | 命令 | 做什么 | 估计（8 卡小时） | 发回给我 |
|---|---|---|---|---|
| 0 | `git pull` 之后，确认 `plan/prereg/paper_a.json` 存在 | 冻结的判定标准，方法运行启动前会检查 prompt 是否改过 | — | — |
| 1 | `edit_code/extra/run_report_sets.sh` | 三份报告集（held-out 数学、TACO 代码、RLVR-IFEval 指令），主运行逐代补打分，B5 粗筛规模检查（只用 CPU）。**必须在克隆任何新运行之前做** | ~3–5 | `$R/report_kl/summary.json`、`$R/extra/subset_rank_check.md` |
| 2 | `edit_code/extra/run_blind.sh` | 完整多 group size 测量表（GPU），B1–B4、27 格 B4(c)、distilled ②，都在挑选集上打分，选出 B4(c) | ~5–8（建表最久） | `$R/extra/b4c_pick.md`、`$R/extra/blind/scores.json` |
| 2b | `edit_code/extra/run_q0star.sh` | Q0\*：damp 取 0.001 / 0.05 / 0.1。每个 damp 要重新量化整个模型 | ~3 | `$R/extra/q0star.md` |
| 3 | `edit_code/extra/run_method.sh 1`，然后 `2`、`3` | N1–N3：中性 prompt，各 5 代，每代自动在报告集上打分。一次只能跑一个 | 3 × ~8 | 每个运行的 `report_kl/summary.json` |
| 4a | `edit_code/extra/run_search.sh evals` | B6 tool_random，3 个种子 × 41 次评测；B5(a) EvoPress-style 多级选择，每代 16 个子代（`LAM` 可改），3 个种子 × 41 次完整评测加粗筛 | ~6 + ~15 | `$R/extra/b5a_s*/search.json`、`b6_s*/search.json` |
| 4b | `edit_code/extra/run_search.sh gpu`（N1–N3 跑完之后） | B5(b)：按 N1–N3 的平均 GPU 小时对齐，3 个种子 | 约等于方法的 GPU 小时 × 3 | 同上，`b5b_s*` |
| 5 | `edit_code/extra/run_w3.sh 1`，然后 `2`；接着 `R=<W3-1 运行> edit_code/extra/run_blind.sh` 和 `R=<W3-1 运行> SEEDS=0 edit_code/extra/run_search.sh evals` | W3 预算：2 次方法运行，加完整 B4(c) 网格、B5(a) 1 个种子、B6 1 个种子 | ~25 | W3 运行的 `report_kl/summary.json`、`extra/b4c_pick.md` |
| 6 | `edit_code/extra/run_ablation.sh b` | E4b：无归档，40 个会话。E4c（`run_ablation.sh c`）默认不跑，有空余时间再跑，只做描述性报告 | ~6 | 运行的 `report_kl/summary.json` |
| 7 | `edit_code/extra/run_final.sh` | 收集所有方法和 baseline 的最终配置。每轮每个配置只起一次服务，一次读完所有集合：第 1 轮读挑选集和三份报告集，第 2、3 轮只读报告集。然后按预注册的标准判定 | ~3–4 | `$R/extra/final_summary.md` |
| 8a | `edit_code/extra/run_accuracy.sh noise`（第 1–2 周，在别的步骤之间的空档做） | 评 BF16、Q0、主运行第 5 代：MATH-500、AIME24/25、GPQA-Diamond、IFEval，测出各集的 BF16−Q0 差距和噪声 | ~10–15 | `$R/extra/accuracy_noise.md` |
| 8b | `TASKS="..." edit_code/extra/run_accuracy.sh final`（第 7 步之后） | 评 N1、B4(c)、最好的搜索种子。样本数按 8a 的结果定 | ~15–25 | `$R/extra/accuracy_final.md` |

**砍的顺序**：先降低准确率的样本数，再把 B5(b) 减到 1 个种子。N1–N3、W3、B4(c) 都不能砍。

**时间估计**（独占 8 卡，KL 批次按 15–20 分钟估，第 1 天实测后再修正）：
- 合计约 115–125 个 8 卡小时，即连续 5 天左右；算上出错和空档，约 6–8 天。
- 和 Paper B 分时共用这台服务器的话，大约翻倍。
- 关键路径是 N1–N3（第 3 步），因为 B5(b) 要等它们跑完才能定 GPU 小时预算，所以第 3 步要尽早开始。

## 第 1 天先确认的四件事

1. 第 1 步的日志里，一次 KL 批次实际用多久（看 `report_run.log` 和打分日志的时间戳）。这决定第 4 步粗筛要跑多少。
2. AIME 表里的 AWQ 行是怎么评的：查 `eval/results` 里对应的模型目录，看是 packed 还是 fake-quant。
3. `$R/run_config.yaml` 里 `editor.explore.gpu_tools` 的值，预期是 false。
4. HF 上有没有 QDA 的 Qwen3.8-27B W4A16 checkpoint。有的话导出一份，用 `score_configs.py` 和 `eval_tasks.sh` 打一行参考。

## 新增和改动的代码

**生成报告集**
- `heldout_traces.py` 新增 `--pool`。默认写到 `report_sets/heldout_<domain>`，指定其他题库时写到 `report_sets/ood_<domain>`。

**每代自动打分**
- `edit_code/report_kl.py` 加上 `run.py` 的 `report_incumbent`：配置里有 `report.kl_sets` 时，每代给 incumbent 打分，Q0 只打一次。
- 结果只写进 `report_kl/`，编辑器看不到。mock 里已核实对话记录中没有这些分数。
- 配置用 `plan/configs/run/A_report_sets.yaml`。

**blind baseline**
- `full_table.py`：完整测量表。
- `allocators.py`：三种代理，加一个精确的动态规划背包（1 MiB 粒度，只对升级部分取整，所以恰好卡预算时也可行）。
- `make_blind.py`：生成 B1–B4、B4(c) 网格、distilled ②，并选出 B4(c)。
- `allocation.damage_lookup`：多个 group size 的表按实测值用，不再"最后一行覆盖前面"。对现有的 g128 表行为不变。

**搜索 baseline**
- `search_baseline.py --proposer evopress`：多级选择，支持 `--full-evals` 和 `--gpu-hours`，GPU 时间按实测秒数累计。
- `subset_rank_check.py`：粗筛规模检查。
- `gpu_hours.py`：统计运行的 GPU 小时。

**最终比较**
- `final_compare.py`：`picks` 收集各方法的最终配置；`score` 让每个配置每轮只起一次服务、读完所有集合，可断点续跑；`summary` 按预注册的标准判定。
- `prereg.py`：冻结和检查判定标准。

**其他**
- `score_configs.py --gptq-damp`：Q0\* 用。每个 damp 有独立的层缓存，因为缓存路径不区分 damp。
- `eval_tasks.sh`：通用准确率评测。
- `clone_gen0.py` 会一并链接 `report_sets/`。
- 配置：N2、N3 是 `A_math_kl_8x1_g5_neutral_s2/s3.yaml`；E4b、E4c 改为中性 prompt。

## 还没准备的

- **第二个模型的最小套件**：要等你定型号，并核实 vLLM 的 packed 格式支持它。定了之后，用同样的脚本按 `R=<该模型的运行>` 再跑第 1、2、3 步（各 1 次）。
- **WikiText-2 / C4 的 PPL**：P2，可砍，没写。
- **B3 启发式规则和 distilled ② 只适用于 W4**：W3 下 4 bit 的底座本身就超预算，脚本会自动跳过并在日志里写明。
