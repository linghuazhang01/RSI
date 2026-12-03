# Paper A 审计 v3：逐条回应 AC 第 1 轮意见（2026-12-03）

v2 中没有提到的条目保持不变。本文件只写改动和新增，回应顺序与 AC 第 6 节一致。

## 代码核实（AC 提到的事实）

- `tools.py:88-92`：hessian_table 只有 g128，所以 `damage_lookup` 按 (key, bits) 取值暂时不会冲突。但它确实会把多个 group size 的行合并，换成多 group size 的表之前必须先修。**采纳**。
- `editor.explore.gpu_tools`：主运行的配置没有设置这一项，repo 默认为 false，服务器上的 run lock 还要再看一眼。但 `tools.py:103-104` 写明 "your final program may call group_error on any config"，也就是说，**最终程序在打分前可以在 GPU 上算没缓存的 g32/g64 GPTQ 误差**。E0 显示第 3–9 代的最终程序确实调用了 group_error。所以模型拿到了 evo 拿不到的信息，用的是没被计入的 GPU 时间。AC 第 9 条**成立，严重程度比 AC 说的还高**：
  - 计入成本：在成本表里记录每个程序的 GPU 时间；
  - 计入公平性：新增的 blind baseline ⑤ 拿到同样的测量，即完整的多 group size Hessian 表。
- `numbers.tex:9`：磁盘大小 18.17 GiB，预算 17.38 GiB（packed 打分口径）。Q0 在磁盘上是否差同样的量，需要在服务器上核实，列为次要。

## 致命问题

**F1：X1 的验收标准是循环的。采纳，并改成两组 baseline。**

- **Blind 组**：写法事先固定，不看运行里的 note。只有这一组能支撑主线 A。
  - ① Hessian 背包。bit ∈ {3,4}，group size ∈ {32,64,128}，gs 系数用人设的 [pilot] 值。
  - ③ Profile 背包，动作空间与 ① 相同。
  - ④ 启发式网格："前 k 层 MLP 用 3 bit，其余用 W4，按敏感度从高到低改成 g32/g64，直到预算用完"，k ∈ {4,8,12,16}。网格的 4 个点计入评测次数。
  - **⑤ 完整测量表 + 精确背包。新增，这是最强的 blind baseline。** 用 GPU 算出每个组在 {3,4} bit × {32,64,128} 下的 GPTQ Hessian 误差，再做多选背包。它用到的测量和模型最终程序通过 group_error 拿到的相同，所以也回应了上面 gpu_tools 那条。
- **Distilled 组**：② 把模型的配方（实测 gs 系数、早层 3 bit）写成固定代码。它是退路 B 的证据（"配方一旦被发现，就能写成代码"），不用来判断谁赢谁输。
- **先修 ⑤ 依赖的代码**：一是 `damage_lookup` 改成按 (key, bits, gs) 取值；二是 `make_configs.py:79` 的 damage 量纲。
- **对 AC "herr 跨层不可比" 的部分反驳**：模型自己第 3–7 代的 DP 用的正是 herr_per_token 之和，而且有效，说明这个量纲能用。solver_hessian 差 265%，更可能是因为它只能用 g128、又允许 2/8 bit。为了不让审稿人卡在这里，⑤ 同时报两种 damage：原始 herr，以及按层用 profile 的整模 KL 归一化后的 herr。

**F2：所有验收都在挑选集上，而且 SelfQuant 只有 1 次运行。采纳。**

- E3（held-out 256 条，与 KL 集同分布、不同题）升为 P0，作为**所有比较的打分集**。挑选集上的数字只放附录。
- E4a-1（原 prompt、新种子）和 E4a-2（中性 prompt）升为 P0，在第 1 周就启动。
- 主比较定在 **41 次评测**：主运行的第 5 代、E4a-1、E4a-2，一共 3 次运行。81 次评测只是主运行的延伸。

**F3：packed AWQ 的说法与事实不符。采纳，归入 M1（致命）。**

- AIME 的 AWQ 行是怎么评的还不知道，要回服务器查 `eval/results` 和对应的模型目录。
- 如果是 fake-quant，或者超了预算：从主表移到表注，并改名为 "activation-aware scaling on the RTN grid (AWQ-style)"。

## 重要问题

**I4：evo 不是 EvoPress；AMQ 被漏掉。部分采纳。**

- evo 改成更忠实于 EvoPress 的版本，叫 "EvoPress-style"：
  - 保留它的 level-switch 变异；
  - 加上原文的多级选择：每代 λ=32 个子代，先用 16 条轨迹的 KL 粗筛，再用 64 条，最后取前 1–2 个做完整 256 条打分。
- 两种对齐都报：
  - 完整评测次数对齐（41）；
  - GPU 小时对齐：粗筛评测按 token 量折算 GPU 时间。
- 3 个种子。
- 不跑官方代码，原因写进附录：官方代码只支持逐层位宽、外部校准数据和 fake-quant，用不了我们的 packed 格式和 tied 单元。
- **AMQ**：EMNLP'25，已正式发表，所以 H12 要求在相关工作里引用和讨论；但 H12 没有要求每个已发表的方法都要跑。H13 只要求支撑 claim 所需的对照。搜索这一类已经由 EvoPress-style（同为 ICML'25 正式发表）、随机和背包覆盖。
  - AMQ 的预测器需要另外训练，而且它的动作空间是 g128 下的逐层 {2,3,4} bit，不含 group size，正好缺了本 setting 的主要杠杆。
  - **结论**：不跑 AMQ，在正文写明理由。列为 P2：有余力时用它的公开代码，在 fake-quant 下跑一个参考点。
  - **保留分歧**：AC 认为不跑会被扣分。

**I5：W3 优先级太低；W4 准确率的判定不是有效的非劣性检验。采纳。**

- E4d（W3）移到第 2 周，P1。
- 准确率改为预先注册的非劣性检验：
  - 数据：MATH-500 + AIME24/25，共 560 题；
  - 判定：SelfQuant − Q0 的配对差，95% CI 下界 > −1.5 分；
  - 另报相对 BF16 的翻转率（flip rate）。
- 能不能 "更好" 留给 W3 去看。

**I6：3% 的阈值与允许的运行间差异不一致。采纳。** 新判定：
- 在 held-out 轨迹上，3 次 SelfQuant 运行（41 次评测，各重打 3 次取均值）**每一次**都低于最好的 blind baseline，也低于搜索 baseline 的**每一个种子**；
- 每次运行对最好 blind baseline 的配对 bootstrap CI 都不含 0。
- prompt 效应只拿来和 E4a-1 的种子差异比较，不再写 "≤3%" 这种等价性判定。

**I7：与 Paper B 争抢算力；ARR 重叠投稿声明。采纳，写入计划，需要用户决定。**

- 两篇共用一台服务器，第 2–3 周的编辑器运行会冲突。需要用户决定优先级，或者再借一台。
- ARR 投稿表要声明与 SelfWrite（2611.29513）作者重叠、主题相关；正文用第三人称引用并划清界限。

**I8：M9 的 novelty 列表和 M3 自相矛盾；ASQ 没读。采纳。**

- novelty 改写如下（详见改写稿）：
  - 唯一的新设定：环里没有比被压缩模型更强的智能。
  - 新证据：这样一个开源 27B 模型，只靠自己的反馈和测量，就**发现**了一个非平凡的配方（扔掉给定的求解器，自己写 DP，自己测 gs 系数，诊断出 Hessian 在边际上排错序）。
  - 与两个负面先例对照：Self-WSP 打平随机；2611.25613 中 LLM 与规则打平。
- 不再把 "联合空间" 和 "packed 合法性" 列为 novelty。
- **ASQ**：OpenReview 的 PDF 要过人机验证，我没法替你完成验证。需要你在浏览器里打开 https://openreview.net/pdf?id=IJweSRZ9jh ，存到 `research_wiki/good_paper/llm_guided_quant/IJweSRZ9jh_ASQ_NeurIPS2026/paper.pdf`，我再读。定标题之前必须读。

**I9：gpu_tools 和代理计算没被计入。采纳，并上调**，见上面的代码核实。

**I10：Q0 没有调参对照；没有 "自身轨迹 vs 通用语料校准" 的消融。部分采纳。**

- Q0 调参（P1，便宜）：均匀 GPTQ 的 act-order 开/关 × damp ∈ {0.01, 0.1}，取最好的作为 Q0\*，主表同时报 Q0 和 Q0\*。
- 自身轨迹 vs 通用语料（P2）：要用 C4 重新标定 GPTQ、重建层缓存，再给 Q0 和最终配置打分。成本中等，放到第 4 周有余力再做。

## 次要问题

全部采纳：
- top-20 KL 的有效性：在 32 条轨迹上，对 4 个配置算全词表 KL 和秩相关，P2。
- 吞吐量和磁盘大小，P1，便宜。
- E4b 标明它检验的是 "反馈有没有用"，不是 "推理是否胜过爬山"。
- arXiv v2 本周就更新，至少改掉 3.88 bit、确定性和 "never given" 三处。
- 匿名化。

## 主线

**采纳 AC 的建议：默认按退路 B 写，A 作为额外收获。**

- **默认（B）**：一个开源 27B 推理模型，环里没有更强的模型、没有标签，只靠自己的反馈就为自己发现了一个非平凡的量化配方。在同样的测量、同样的评测次数下，它与最强的 blind baseline 相当或更好，并且优于搜索 baseline；配方可读，可以写成固定代码复现。
- **额外收获（A）**：如果 I6 的判定成立，再加一句 "beats every blind fixed-code and search baseline"。

## 修订后的 4 周计划

**第 1 周（P0）**
- 第 1 天：给 KL 批次计时。
- E3 生成轨迹（领域内 held-out，加领域外的通用对话和代码各 256 条）。
- 修 `allocation.py`；建多 group size 的 Hessian 表；跑 blind ①③④⑤ 和 distilled ②。
- E2 改成 EvoPress-style，3 个种子；tool_random 3 个种子。
- 启动 E4a-1。
- 写作：换 ACL 模板；按 M1 收窄表述；加 Limitations；完整 prompt 放附录。
- 更新 arXiv v2。

**第 2 周**
- E4a-2（P0）。
- E4d W3（P1）。
- E2b 统一重打。
- Q0\* 调参（P1）。

**第 3 周**
- E4b（P1）。
- E4c（P1，标明同时去掉了 3 样工具）。
- 准确率评测：6 个模型（BF16、Q0\*、SelfQuant 主运行第 5 代、最好的 blind baseline、最好的搜索 baseline、W3 的 SelfQuant 和 Q0）× {MATH-500、AIME24/25、GPQA-Diamond、IFEval}。
- 吞吐量。

**第 4 周**
- 重打、CI、写作。
- 有余力再做 P2：自身轨迹 vs 通用语料校准，top-20 KL 检查，AMQ 参考点。

**砍掉**
- E4e（隐藏 note）。
- M3(a) 的编辑器身份对照（除非用户坚持要）。
- MGSM。
- 第 1 代、第 3 代和 solver_default 的 AIME 评测。

## 需要用户决定

1. 与 Paper B 争抢算力：两篇的优先级，或者能不能再借一台服务器。
2. 编辑器身份对照（M3(a)）：做，还是把 claim 收窄。
3. ASQ 的 PDF：需要你手动下载。
4. 主线默认按 B 写，你是否接受。
