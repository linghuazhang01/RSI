# Paper A：E0–E2 执行 prompt（2026-12-01 定稿，2026-12-02 更新）

**2026-12-02**：E0–E2 已跑完。下一步只需要最上面那段 prompt：重跑 E2（从 Q_0 出发、10 代），再跑 E2b（查复现原因 + 统一重打）。
下面 E0–E2 的旧 prompt 留作参考；E2 的 prompt 已改成新版本。

---

## 下一步 prompt：拉取代码，重跑 E2（从 Q_0 出发），再跑 E2b

````text
你在 SelfQuant（Paper A）项目的服务器上工作。规则：不改代码和配置，不删除已有文件，不提交或推送 git，不杀任何进程。

背景：E0、E1、E2 已经跑完。这一步做两件事：
- E2 的两个搜索 baseline 改为从 Q_0（均匀 W4 g128 GPTQ）出发，跑和主运行一样的 10 代（81 次 KL 评测）。旧结果在 e2_evo_s0 / e2_toolrand_s0，不要动，它们是起点消融。
- E2b：E1 里最终配置重打比记录值高 0.25%，先查原因，再把每种方法的最终配置用新的评测各重打 3 次。

1. 进入仓库根目录，执行 git pull --ff-only origin main。确认 edit_code/extra/run_e2.sh、run_rescore.sh、repro_check.py、rescore.py、e2_summary.py 都存在。
   pull 失败（有本地改动或分叉）就停下来，把 git status 贴给我。
2. export R=experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed
   如果 ~/venvs/rsi-gpu/bin/python 不存在，找到 launch.sh 用的 vLLM 环境的 python，再 export PY=<路径>。
   nvidia-smi 应显示 8 张卡空闲，否则停下来告诉我。
3. 依次执行，前一个成功才跑下一个。用 nohup 放到后台，定期看日志：
   nohup bash -c 'edit_code/extra/run_e2.sh && edit_code/extra/run_rescore.sh' > $R/extra_e2q0_rescore.out 2>&1 &
   - 日志开头应有 "evo (EvoPress-style), start uniform, 10 generations x 8"。如果写的不是 10 代，停下来告诉我主运行有几个 gen_* 目录。
   - evo 和 tool_random 的第 0 代（start）KL 应等于 Q_0 的 0.003263，不相等就标出来。
   - 任一步失败：贴回报错，以及对应 $R/extra/<e2_evo_q0_s0|e2_toolrand_q0_s0|repro|rescore_r1|rescore_r2|rescore_r3>/log.txt 的最后 50 行。
   - 偶发错误（端口占用、server 启动超时）可以重跑同一条命令，已完成的评测会读缓存。不要改代码。
4. 全部跑完后，贴回这几份文件的全文：
   - $R/extra/e2_summary.md
   - $R/extra/repro/report.md
   - $R/extra/rescore_summary.md
   再用中文写几行要点：
   - repro/report.md 的结论（Verdict）是哪一种：配置变了、权重变了，还是两者都一样；
   - Q_0、最终配置、solver_default 多次打分的波动有多大；
   - rescore_summary.md 里 41 次和 81 次评测下，SelfQuant 和 evo、tool_random 的配对比较（数字和区间）；
   - 各步耗时。
5. 做完就停，不要跑别的实验。
````


每段 prompt 都可以直接粘给服务器上的 agent（Claude Code / Codex）。按顺序一次一段：E0 → E1 → 停下来看结果 → E2。
每段只调用一个执行脚本：`edit_code/extra/run_e0.sh`、`run_e1.sh`、`run_e2.sh`。不用 agent 的话，手动执行同一条命令也一样。
完整说明、5 个 baseline 和公平性的说明，见 `PAPER_A_EXPERIMENT_RUNBOOK.md`。

**前提**：服务器仓库已同步到包含 `edit_code/extra/run_e*.sh` 的版本。
**脚本默认值**：
- `PY=~/venvs/rsi-gpu/bin/python`
- `R=experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed`
- `GPUS=0,1,2,3,4,5,6,7`

不对的话，用环境变量覆盖。

---

## Prompt E0：现有运行的分析（只用 CPU，几分钟）

````text
你在 SelfQuant（Paper A）项目的服务器仓库根目录工作。任务：运行一个纯 CPU 的分析脚本，并回报结果。
规则：不改任何代码和配置，不删除文件，不提交 git，不占用 GPU。

背景：主运行 experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed 做了 5 代、每代 8 个会话。冻结的 BF16 模型 M_0 写量化程序，在 256 条 M_0 自己的参考文本上，按 KL(M_0 || 量化模型) 选最优。Q_0（均匀 W4 g128 GPTQ）的 KL 是 0.003263，最终是 0.002908。这一步检查：提升是不是噪声、是不是在同一组文本上挑出来的，以及模型是不是照抄了 prompt 示例或 llama.cpp 的经验规则。

1. 确认脚本存在：ls edit_code/extra/run_e0.sh。如果 ~/venvs/rsi-gpu/bin/python 不存在，找到 launch.sh 用的 vLLM 环境的 python，用 PY=<路径> 传给脚本。
2. 找已有 AIME 结果的逐题输出：eval/results/ 或其他位置，目录名含 aime；目录里有 aime24.jsonl / aime25.jsonl，每行有 id 和 sample_scores。要找 SelfQuant 第 5 代、均匀 GPTQ、BF16，以及 RTN、AWQ-lite（如果有）。
   - 找到了，执行：AIME_REFS="selfquant=<目录> gptq=<目录> bf16=<目录> [rtn=<目录>] [awq=<目录>]" edit_code/extra/run_e0.sh
   - 找不到，执行：edit_code/extra/run_e0.sh，并告诉我你找过哪些目录。
3. 读 experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed/extra/analysis/report.md，用中文回报下面几项，直接摘数字，不要改写结论：
   a. 每代 incumbent 的 KL、相对 Q_0 的变化（%）和 95% 区间；第 5 代的区间是否完全在 0 以下。
   b. split-half：在没参与选择的那一半文本上，最终配置相对 Q_0 的变化（均值和区间），以及 Spearman 排序一致性。
   c. 最终配置和 solver 默认解 bit 相同的比例；和 prompt 示例的重合度；和 k-quant 规则的重合度（kq 列对比表头的 chance）。
   d. 每代成本，以及实际 KL 评测次数。
   e. 报告里的 NaN、缺失或异常。
4. 贴回 report.md 全文，以及 extra/analysis/aime_ci.txt（如果有）。
````

---

## Prompt E1：两个一次性 baseline 和参考行（占满 8 卡，一批 packed + 一批 dequant）

````text
你在 SelfQuant（Paper A）项目的服务器仓库根目录工作。任务：运行一个 KL 打分脚本，并回报结果。
规则：不改任何代码和配置，不删除已有文件，不提交 git，不杀任何进程。
下文的 $R 指 experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed（先 export R=这个路径）。

背景：主运行 experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed 里，冻结的 M_0 写量化程序，按 KL(M_0 || 量化模型) 选最优：Q_0 = 0.003263，最终 = 0.002908。这一步在完全相同的设置下给下面这些配置打 KL：同一个 M_0 和层缓存、同一批 M_0 自生成文本的校准、同一字节预算、同一 packed 格式、同一批 256 条参考文本。
- solver_default：编辑器自己的求解器 solve_allocation 用默认参数，代表"只有工具、没有模型"。
- solver_hessian：同一个背包，代价换成 Hessian 误差，类似 HAWQ。
- 参考行：均匀 RTN；AWQ-lite / GPTQ / RTN 的 fake-quant 版本。
- 自检：Q_0 和最终配置各重打一次。
- prompt_example：prompt 卫生检查。

1. 前置：
   - nvidia-smi 应显示 8 张卡空闲。有别的进程就停下来告诉我，脚本本身也会拒绝运行。
   - 如果 ~/venvs/rsi-gpu/bin/python 不存在，用 PY=<vLLM 环境的 python> 传给脚本。
2. 后台运行，并定期查看日志直到结束：
   nohup edit_code/extra/run_e1.sh > experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed/extra_e1.out 2>&1 &
   - 先记下 $R/logs/edit_run.log 里一次 KL 评测大概多久，用来估计总耗时。
   - 中途失败：贴回报错，以及 $R/extra/e1_main/log.txt 或 $R/extra/e1_dequant/log.txt 的最后 50 行。偶发错误（端口占用、server 启动超时）可以重跑同一条命令，已经打过分的配置会读缓存。不要改代码。
3. 跑完后贴回 $R/extra/e1_summary.md 全文，并用中文单独说明：
   - 复现检查：Q_0 和 run_final 重打的相对差。Q_0 标了 "DIFFERS" 就醒目标出；只有 run_final 标 DIFFERS 是预期内的。
   - solver_default 和 solver_hessian 的 KL，以及它们和 SelfQuant 最终配置谁低、差多少。
   - 总耗时。
4. 做完就停。不要接着跑 E2 或其他任何实验：下一步取决于 solver_default 的结果，由我决定。
````

---

## Prompt E2：两个搜索 baseline

已被最上面的"下一步 prompt"取代：现在 E2 从 Q_0 出发、跑和主运行一样的代数，并接着跑 E2b。只想单独跑 E2 时，执行 `edit_code/extra/run_e2.sh`（从 Q_0 出发）；复现第一版用 `START=solver_default GENS=5 edit_code/extra/run_e2.sh`。

---

## 一段式 prompt：拉取代码，依次跑 E0 → E1 → E2 → E2b（新服务器或新运行从头做时用）

````text
你在 SelfQuant（Paper A）项目的服务器上工作。规则：不改代码和配置，不删除文件，不提交或推送 git，不杀任何进程。

1. 进入仓库根目录，执行 git pull --ff-only origin main。确认 edit_code/extra/run_e0.sh、run_e1.sh、run_e2.sh 都存在。
   pull 失败（有本地改动或分叉）就停下来，把 git status 贴给我。
2. export R=experiment_records/A_math_s42_single_simple_kl_8x1_g5_frozen_packed
   如果 ~/venvs/rsi-gpu/bin/python 不存在，找到 launch.sh 用的 vLLM 环境的 python，再 export PY=<路径>。
   nvidia-smi 应显示 8 张卡空闲，否则停下来告诉我。
3. 依次执行，前一个成功才跑下一个。用 nohup 放到后台，定期看日志：
   nohup bash -c 'edit_code/extra/run_e0.sh && edit_code/extra/run_e1.sh && edit_code/extra/run_e2.sh && edit_code/extra/run_rescore.sh' > $R/extra_e0_e2.out 2>&1 &
   - 任一步失败：贴回报错，以及对应 $R/extra/<e1_main|e1_dequant|e2_evo_q0_s0|e2_toolrand_q0_s0|repro|rescore_rN>/log.txt 的最后 50 行。
   - 偶发错误（端口占用、server 启动超时）可以重跑同一条命令，已完成的评测会读缓存。
   - E1 结束后，如果 $R/extra/e1_summary.md 里 Q_0（uniform_gptq_w4g128）那一行标了 "DIFFERS"，就停掉后台任务，先把 e1_summary.md 贴给我。只有 run_final 标 DIFFERS 不用停，E2b 会处理。
4. 全部跑完后，贴回这几份文件的全文：
   - $R/extra/analysis/report.md
   - $R/extra/e1_summary.md
   - $R/extra/e2_summary.md
   - $R/extra/repro/report.md
   - $R/extra/rescore_summary.md
   再用中文写几行要点：
   - 第 5 代 KL 相对 Q_0 的 95% 区间；
   - split-half 留出那一半上的提升；
   - 两个复现检查的结果；
   - rescore_summary.md 里 SelfQuant 和 solver_default、evo、tool_random 的重打值比较（41 次和最后一代两个评测次数）；
   - repro/report.md 的结论；
   - 各步耗时。
````
