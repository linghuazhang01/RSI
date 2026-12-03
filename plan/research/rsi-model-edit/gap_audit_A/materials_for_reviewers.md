# Materials for reviewers: Paper A (SelfQuant), target ACL 2027 via ARR (January 2027 cycle)

## 1. The submission

The paper draft is LaTeX at `/Users/linghuazhang/Desktop/Project/RSIModelEdit/paper/self_edit/`:
- `main.tex`
- `sections/abstract.tex`, `introduction.tex`, `method.tex`, `experiments.tex`, `results.tex`, `discussion.tex`,
  `related_work.tex`, `conclusion.tex`, `appendix.tex`
- numbers as macros in `sections/numbers.tex`

The draft describes the 5-generation version of the run. The authors will submit a revised version with the
additional results in Section 3 below. Read the whole draft, appendix included.

Code is at `/Users/linghuazhang/Desktop/Project/RSIModelEdit/edit_code/`. Main files:
- `prompts.py`: the editor's prompt
- `tools.py`: the editor's tools
- `allocation.py`: `solve_allocation`
- `extra/`: the baseline scripts
- `extra/make_configs.py`: how the solver baselines were built

The run config is `plan/configs/run/A_math_kl_8x1_g5_frozen_packed.yaml`. You may read the code to check whether the
paper matches what was run.

## 2. ARR review form (official, aclrollingreview.org/reviewform)

Fields:
- Paper Summary
- Summary of Strengths
- Summary of Weaknesses (numbered)
- Comments/Suggestions/Typos
- Reviewer Confidence (1–5)
- Soundness (1–5, half points). Anchors:
  - 4: sufficient support for all claims
  - 3: sufficient support for main claims
  - 2: some main claims not sufficiently supported; major technical or methodological problems
- Excitement (1–5)
- Overall Assessment:
  - 5: award
  - 4: Conference
  - 3.5: Borderline Conference
  - 3: Findings
  - 2.5: Borderline Findings
  - 2: Resubmit next cycle
  - 1.5: Resubmit after next cycle
  - 1: Do not resubmit
- Limitations and Societal Impact
- Ethical Concerns
- Reproducibility (1–5)
- Software (1–5)

Relevant ARR reviewer guidelines (official, aclrollingreview.org/reviewerguidelines):
- **Scope.** Work on ML, efficiency, agents, etc. "should clearly make a contribution to processing of human
  language. This means that the utility of any proposed methods should be shown in natural language evaluations."
  Interdisciplinary contributions should have a substantial share of references from the CL community.
- **H12, missing references.** A missing reference is a problem only if the work was *published* (not just put on
  arXiv) 3+ months before the submission deadline. Otherwise it belongs in suggestions.
- **H13, extra experiments.** Extra experiments are "nice to have" unless they are needed for the claim the authors
  make.

## 3. Additional results the authors have, not yet in the draft (facts from the run logs)

### Main run, now 10 generations

Incumbent KL after each generation:

| gen | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| KL | 0.003956 | 0.003269 | 0.003061 | 0.002921 | 0.002908 | 0.002867 | 0.002841 | 0.002841 | 0.002841 | 0.002838 |

- Uniform W4 g128 GPTQ (Q_0): 0.003263.
- Valid candidates per generation: 8, 6, 8, 5, 7, 6, 8, 4, 4, 5 (out of 8).
- Generation 1 has no feedback. All 8 of its candidates (KL 0.00396–0.00870) are worse than Q_0.

### E0: CPU analysis

- Paired bootstrap over the 256 traces: gen 10 vs Q_0 is −13.0% [−14.1, −11.9].
- Split-half replay of the acceptance rule: on the unseen half, −12.9% (5–95%: −13.7 to −11.9). Spearman of the 61
  candidates between halves: 0.994.
- **Final configuration:**
  - 85% of linear parameters at 4-bit and 15% at 3-bit. The 3-bit groups are early layers (layers 0–15 gate_up,
    0–8 down).
  - All GPTQ. Group sizes: g32 25.3%, g64 20.8%, g128 53.9%.
  - No 8-bit, 2-bit or 16-bit.
  - Average bits including scale overhead: 4.156, the same as Q_0 (same bytes). The draft's "3.88 bits" counts code
    bits only.
- 32.6% of units match the solver default's bit choice.
- Final programs never call `solve_allocation`. The model wrote its own DP knapsack over GPTQ Hessian error, with
  group-size factors it measured via `group_error`.
- **Accepted lineage, from the model's own notes:**
  - gen 1: knapsack over {3,4,8} bits.
  - gen 3: dropped 8-bit ("8-bit herr ~0, byte-inefficient") and moved to g64.
  - gen 4: g32.
  - gen 5–7: re-optimized the group-size mix with measured factors (f64 ≈ 0.65–0.80, f32 ≈ 0.40–0.63).
  - gen 10: noticed "the hessian misranks at the margin" and made 3 byte-neutral swaps guided by the profile table.
- No overlap with the prompt's example allocation or with llama.cpp's k-quant rule.
- **Cost:**
  - Per generation: 8 sessions, 141–334 tool rounds, 8–18M prompt tokens and 0.6–1.0M completion tokens.
  - Editor wall time ~1.0–1.4 h per generation on 8 H20 GPUs (TP8). Generation 6 took 13.5 h, an anomaly.
  - Total over 10 gens: ~143M prompt tokens.
  - The wall time of one KL scoring batch (8 candidates, one per GPU) is not in this summary.

### E1: one-shot baselines (same packed format, same budget, KL)

| config | KL | vs Q_0 |
|---|---|---|
| run_final (re-scored) | 0.002845 | −12.8% |
| Q_0 uniform GPTQ W4 g128 | 0.003263 | 0 |
| prompt_example (the allocation in the prompt's example note) | 0.004219 | +29.3% |
| solver_default (`solve_allocation` defaults: profile table, bits {2,3,4,8,16}, group size 128 only) | 0.009046 | +177% |
| solver_hessian (same knapsack on GPTQ Hessian error, g128 only) | 0.011916 | +265% |
| uniform RTN W4 g128 | 0.015129 | +364% |

Fake-quant: AWQ-lite 0.007532 vs GPTQ 0.003228.

Re-scoring the same non-uniform config three times gave 0.009046 / 0.009045 / 0.009039. Q_0 re-scores exactly. The
final incumbent re-scored 0.25% above its recorded value. KL scoring of non-uniform packed configs is therefore
slightly nondeterministic, and the recorded minimum is biased low.

### E2, first version: searches started from solver_default (now being re-run from Q_0)

| method | 41 evals |
|---|---|
| evo (EvoPress-style level mutation over the editor's (bits, group size) levels) | 0.009045 → 0.008902 |
| tool_random (`solve_allocation` with random arguments) | 0.003259 at gen 1; 0.003105 at 41 evals (−4.8% vs Q_0) |
| SelfQuant | 0.002908 at 41 evals |

### AIME (5-generation incumbent, already in the draft)

avg@16 over AIME24 and AIME25 (60 problems):

| model | avg@16 |
|---|---|
| SelfQuant gen 5 | 80.11 |
| GPTQ | 79.27 |
| AWQ-lite | 78.96 |
| RTN | 74.48 |
| BF16 | 82.19 |

No confidence intervals.

### Public preprint

A v1 of this paper (5-generation version, the same claims as the draft) is public on arXiv (2611.40586, 2026-11-30).
ARR permits preprints.

## 4. Experiments the authors plan (runbook)

`/Users/linghuazhang/Desktop/Project/RSIModelEdit/plan/research/rsi-model-edit/PAPER_A_EXPERIMENT_RUNBOOK.md`

Summary of the plan:
- **E2.** evo and tool_random from Q_0 with the same evaluation count (41 / 81).
- **E2b.** Re-score every method's final pick 3× in the same batches.
- **E3.** Held-out KL on 256 new self-generated traces.
- **E4a.** Neutral prompt plus another editor seed, 5 gens. This is the second run.
- **E4b.** No iteration: 40 independent sessions in 1 generation.
- **E4c.** No measurement tools: 40 sessions.
- **E4d.** W3 budget, optional.
- **E5.** 8 AIME evaluations: evo best, solver_default, the neutral run, gen 1, gen 3, the no-iteration best, and others.

Compute: one 8×H20 server, about 4 weeks to the ARR deadline.

## 5. Related work

### 5A. Published at top venues (venue verified on official pages)

| paper | venue | what it does | baselines | budget-matched non-LLM control | relation |
|---|---|---|---|---|---|
| EvoPress (2410.14649) | ICML'25 | evolutionary search over per-layer compression levels (quant bits, sparsity, depth), no LLM; KL fitness | uniform GPTQ, DP (SPDY-like), best-of-32 random, OWL; all re-run with unified calibration | n/a, it is the search | non-LLM search baseline |
| AutoPrune (2511.15390) | ICML'26 | GPT-4o writes pruning metric formulas (Graph-CoT) | Magnitude, SparseGPT, Wanda; OWL/ER allocation | none (625 candidates vs one-shot baselines) | LLM-designed compression; "self" names the LLM class, not the pruned model |
| Pruner-Zero (2406.02924) | ICML'24 | genetic programming of symbolic pruning metrics, no LLM | Magnitude, SparseGPT, Wanda | weak random curve | non-LLM search reference |
| DiscoPOP (2406.08414) | NeurIPS'24 | GPT-4 writes preference loss code, closed loop | DPO, SLiC, KTO re-run | only on CIFAR | LLM-driven discovery; lists self-improvement as future work |
| EvoPrompting (2302.14838) | NeurIPS'23 (>2 years; kept for its budget-matched design) | code LM as mutation/crossover operator | REA, BOHB, hand designs | yes: naive few-shot, random parents, matched by samples, invalid candidates counted | design reference |
| Self-calibration (2410.17170) | NAACL'25 | the model generates its own calibration data for PTQ | C4/WikiText/random/Cosmopedia calibration | data-matched | source of the self-calibration component |
| LLM-QAT (2305.17888) | ACL Findings'24 | data-free QAT with the model's own generations | real data | n/a | self-generated data for quantization |
| AMQ (2509.12019) | EMNLP'25 | AutoML mixed-precision search for LLMs (bits per layer) | GPTQ, AWQ, one-shot sensitivity, greedy | n/a | mixed-precision search |
| SliM-LLM | ICML'25 | group-wise mixed precision | uniform and mixed-precision PTQ | n/a | mixed precision (format not packable here) |
| IMPQ (2509.15455) | ACL Findings'26 | MILP layer allocation 2/4-bit | outlier/activation heuristics, LLM-MQ | n/a | mixed precision |
| ScaleBITS (2602.17698) | NeurIPS'26 | block-wise 1–8 bit greedy | RTN, GPTQ, SliM-LLM, GuidedQuant | n/a | mixed precision |
| ASQ (OpenReview IJweSRZ9jh) | NeurIPS'26 | auxiliary LLM marks semantically important positions, AWQ-like scaling; abstract says "self-quantization" | unknown | unknown | NOT read in full (PDF not obtained) |

### 5B. arXiv preprints of the last 12 months (not peer-reviewed)

| paper | v1 | what it does | non-LLM control | relation |
|---|---|---|---|---|
| QDA (2611.23388) | 2026-11 | Claude Code (Opus 5.5) composes PTQ recipes from 21 methods at fixed formats; KL to BF16 on BF16 traces (top-k lower bound) | greedy and ASHA on one model; the agent wins by 0–1.2 pt | closest: same KL signal, same Qwen3.8-27B; external agent; per-module bits forbidden. Reports Qwen3.8-27B W4A16 ≥ BF16 on its own metric |
| AutoQS (2611.11975) | 2026-11 | an external LLM (Qwen-Plus) proposes per-layer/operator GPTQ group-size allocations at fixed W4 | random proposer with the same 100 rounds: 73.45 vs LLM 73.85; no-feedback LLM | same lever (group-size allocation at W4, GPTQ); external LLM |
| CompressionBench (2611.06858) | 2026-11 | 6 coding agents compress Qwen3.8-27B etc. within 8 h to a fixed size | none | same model, fixed-size compression; external agents; lists "compressed model compresses itself" as future work |
| APQF (2608.05499) | 2026-08 | an external LLM reads profiling and sensitivity tables, plans per-layer bits and pruning (CNN/ViT, QAT) | no-profiling ablation | LLM reads sensitivity tables to allocate bits |
| TAP (2512.07419) | 2025-12 | LLM evolves mixed-precision sensitivity proxies | none | LLM for mixed precision |
| HAQA (2601.03484) | 2026-01 | GPT-4 tunes QAT and deployment configs | BO, random, NSGA-II | LLM tunes quantization |
| QuantForge (2609.34680) | 2026-09 | AlphaEvolve-style LLM edits quantizer code (MXFP4) | other LLM-evolution variants, 240 evals | LLM evolves quantizers |
| Fan et al., Language Models Can Rewrite Their Own Weights (2611.21885) | 2026-11-16 | a frozen Qwen3.5-27B edits its own weights by reasoning with tools | none | self-editing of own weights (not compression) |
| Self-Upgrading Embodied Agents (2611.31117) | 2026-11-23 | the same group; a 27B agent edits one of its own tensors and gates with itself | none | same narrative, not compression |
| Self-WSP (2611.28833) | 2026-11-21 | a 0.8B model writes JSON weight edits from its own tensor statistics | ties random search | negative precedent for self weight programming |
| BaseRSI (2611.24578) | 2026-11-18 | frozen Qwen3.8-27B as improver, paired Holm gate, rebuild from original weights | n/a | same loop skeleton |
| Recursive Self-Editing / SelfWrite (2611.29513) | 2026-11-22 | **overlapping authors**: Qwen3.8-27B writes LoRA edits of itself, 8 candidates per generation, gate | n/a | same loop skeleton; the authors' own concurrent work, also aimed at ARR |
| Can an LLM Repair a LM in Weight Space (2611.25613) | 2026-11 | an external LLM vs same-observation rules for repairing faults in small models | rules, scripted and Bayesian search: ties (Holm p ≥ 0.56) | negative precedent: LLM ≈ rule |
| Which Decisions Low-Bit Quantization Breaks (2608.06564) | 2026-08 | label-free flips, teacher forcing on the FP model's own continuations | sensitivity allocation loses to its reverse in 6/16 cases | KL-on-own-traces measurement precedent |
| Hu & Ramachandran (2609.01587) | 2026-09 | where quantization damage lives | finer global group size beats local 8-bit repair by 21–52 points | supports "group size is the better lever" |
| Closed-Form Fisher-Guided Compression-Rate Allocation (2611.35589) | 2026-11-26 | closed-form Fisher knapsack allocation | uniform, Bolaco, FLRC | possible cheap non-LLM allocation baseline (abstract only) |
| Anosognosia (2610.06174) | 2026-10 | models cannot tell whether they are quantized (no CoT, no tools) | n/a | background on self-knowledge |

Naming collisions:
- Self-Distilled Quantization (SDQ, ACL 2023)
- Self-Compressing Neural Networks (2301.13142)
- Self-Pruner (2502.14413)
