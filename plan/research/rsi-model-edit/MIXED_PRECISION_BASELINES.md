# 混合精度（非均匀 bit 分配）权重量化论文的 baseline 怎么设（2026-12-01）

检索方式：子任务逐篇读实验部分，并对照 llama.cpp 源码核实。每条都附了来源；标"未核实"的是没找到原文依据的地方。

## 一、各论文的 baseline

分类：(a) 均匀量化；(b) 人写规则或启发式；(c) 敏感度指标分配（Hessian、Fisher、KL/PPL 剖析，配合贪心、ILP 或背包）；(d) 搜索；(e) 其他。

| 论文 | 粒度 | 预算口径 | baseline | 校准数据统一吗 / 重跑还是抄 |
|---|---|---|---|---|
| EvoPress，ICML'25 [abs](https://arxiv.org/abs/2410.14649) | 每个线性层，GPTQ 2–6 bit | 平均 bit，含 group scale 开销 | (a) 均匀 GPTQ；(c) 最小化 NMSE 的 DP（类似 SPDY）；(d) 32 个随机配置取最好。OWL 不如均匀量化，被有意去掉 | 统一用 Fineweb-Edu；重跑 |
| SliM-LLM，ICML'25 [html](https://arxiv.org/html/2405.14917) | 层内按 group（g128）给 N±1 bit | 平均 bit 相同 | (a) RTN、GPTQ、AWQ、QuIP、OmniQuant、AffineQuant；(c) APTQ、LLM-MQ；(e) PB-LLM | WikiText2；部分数字疑似照抄（未核实） |
| LLM-MQ，NeurIPS'23 workshop [pdf](https://nicsefc.ee.tsinghua.edu.cn/nics_file/pdf/5c805adc-b555-499f-9882-5ca35ce674b5.pdf) | 层，{2,3,4} bit，ILP | 权重内存 | 只有 (a) RTN、AWQ、SqueezeLLM，没有混合精度 baseline | 未核实 |
| APTQ，DAC'24 [html](https://arxiv.org/html/2402.14866) | 层（Hessian trace） | 4R+2(1−R) | (a) GPTQ、RTN 等；(e) OWQ、PB-LLM；**消融里有"手工按块分配" (b)** | C4 |
| CMPQ [html](https://arxiv.org/html/2410.13056) | 通道，按激活范数 | 平均 bit，"同等存储" | (a) RTN、GPTQ、AWQ、QuIP(#)、GPTVQ、VPTQ；(c) LLM-MQ；附录有 SliM-LLM、SqueezeLLM | C4 |
| MixLLM，MLSys'26 [html](https://arxiv.org/html/2412.14590) | 输出通道，4/8 bit | 8 bit 通道占比 | (a) 约 11 种；(b) 按 outlier 的 Atom、SqueezeLLM；(c) SliM-LLM | 校准数据不统一；表 3 照抄 |
| AMQ，EMNLP'25 [html](https://arxiv.org/html/2509.12019v1) | 线性层，{2,3,4} g128 | 平均 bit ±0.005 | (a) GPTQ、AWQ；(e) PB-LLM、BitStack；附录 G：按 JSD 敏感度一次性排序、贪心敏感度分配 (c) | 未核实 |
| IMPQ，ACL Findings'26 [html](https://arxiv.org/html/2509.15455v1) | 层，2/4 bit，MILP | 平均 bit 区间 | (b) ZD outlier 比例、激活范数、LIM；(c) LLM-MQ；没有搜索 baseline | C4 |
| ScaleBITS，NeurIPS'26 [html](https://arxiv.org/html/2602.17698v1) | 64×128 块，1–8 bit，贪心 | 平均 bit | (a) RTN、GPTQ；(c) SliM-LLM、GuidedQuant；附录有 AMQ (d) 等 | 未核实 |
| CASA（预印本）[html](https://arxiv.org/html/2609.25916) | 模块（Q/K/V/O/Gate/Up/Down），2–8 bit | BPW，含 scale 和 zero | (a) 均匀；(c) Q-Palette（多选背包） | C4 GPTQ |
| FAMPWQ（预印本）[html](https://arxiv.org/html/2608.24945) | 线性层 | 按参数量加权的平均 bit | (a) RTN、GPTQ、AWQ 等；(e) OWQ、AMQ；(d) 贪心、BO、SA、GA、随机；(b) 权重幅值 | 统一 C4 |
| HAWQ-V2/V3、HAQ（CNN） | 层 | 大小 / BOPS / 延迟 | HAWQ-V1（bit 手选）、HAQ（RL）、PACT（手工策略）、均匀；V3 把首尾层固定 8 bit，当作"标准做法" | 多为照抄 |

## 二、部署工具里的分配规则

- **llama.cpp k-quant：纯人写规则。** 见 [`llama_tensor_get_type_impl`](https://github.com/ggml-org/llama.cpp/blob/103b19e9ffff215509c9066a128dfea86cf68069/src/llama-quant.cpp#L516-L736)。核心函数是 `use_more_bits(i,n) = i < n/8 || i >= 7n/8 || (i - n/8) % 3 == 2`。
  - Q4_K_M：在这些层上，attn_v 和 ffn_down 用 Q6_K；output 用 Q6_K；其余是 Q4_K。平均约 4.8 bpw，高于 W4 g128。
  - Q4_K_S：只在前 4 层给 attn_v 用 Q5_K，只在前 n/8 层给 ffn_down 用 Q5_K。
  - Q3_K_M：基础类型 Q3_K；attn_v 和 ffn_down 用 Q4/Q5；attn_output 用 Q4_K。
  - imatrix 只影响张量内部的舍入，不改变类型选择。
- **llama.cpp 新的 `--target-bpw`：测量加规则的混合。** 在字节预算下做拉格朗日背包，代价是 imatrix 加权的逐张量误差。它保留了手工加权：ffn_down ×6、output ×3、tied embedding ×2.5、attn_v ×1.25。
- **Unsloth Dynamic 2.0**：每个模型单独调，用 1.5M token 校准，具体怎么选没有公开。早期 DeepSeek-R1 版本是按张量类型的手工规则。
- **ExLlamaV2、AutoRound AutoScheme**：都是先测量、再求解。

## 三、有没有学术论文把 k-quant 或"首尾层高精度"当 baseline

没有找到同预算下这样做的同行评审论文。最接近的几个：
- DQ3_K_M 技术报告：和 Q3_K_M、Q4_K_M 比，但大小没对齐；
- APTQ：消融里有"手工按块分配"；
- AMQ：把 outlier 层固定在 4 bit；
- CNN 文献：把首尾层 8 bit 当作约束，不当作 baseline。

## 四、对 Paper A 的含义

- **常规配置**：几个 bit 宽的均匀量化，加上"敏感度 + ILP/背包/贪心"。较强的论文还会再跑一个已发表的混合精度方法（SliM-LLM、LLM-MQ、AMQ、EvoPress）。
- **Paper A 已经有的**：均匀 RTN/GPTQ/AWQ、两种背包、随机、EvoPress 式搜索、k-quant 风格规则、prompt 示例。
- **Paper A 缺的**：
  - outlier 或激活范数类的启发式打分，通过同一个求解器换成 bit；
  - 一个规则更轻、更贴近 Q4_K_S 的 k-quant 变体，用来说明规则怎样缩进预算；
  - 多个预算点：W3 比 W4 更能拉开差距；
  - 一个在我们设定上重跑的已发表方法。
- **不兼容的**：SliM-LLM 是层内按 group 混合 bit，我们的 packed 格式只支持"每个模块组一个设置"，没法部署。只能写成格式不同、不在比较范围内，或者只在 fake-quant 下做参考。
