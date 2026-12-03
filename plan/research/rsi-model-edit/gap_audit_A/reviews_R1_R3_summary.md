# R1–R3 independent ARR reviews: key points (2026-12-02; Fable 5.2; each reviewer saw only the paper, code and materials, not the audit)

## R1, method

**Scores:** Soundness 2, Excitement 2.5, Overall 2, Confidence 4, Reproducibility 3.

**Weaknesses:**
1. Q_0 sits in the prompt's schema default, and the prompt carries an allocation example and an additivity prior. The base.yaml group-size factors are "[pilot]". This contradicts "never given to the loop".
2. There is no budget-matched non-LLM search. Even from a bad start, tool_random reached 0.003259 in 8 evaluations, better than SelfQuant's gen 1 and gen 2.
3. The solver baselines use the RTN profile from 64 texts of at most 512 tokens, g128 only and 2-bit allowed, so they are not credible. A {3,4}-bit solver with multiple group sizes is missing.
4. The "3.88 bits" figure is misleading; the gain comes from the group-size lever, which AutoQS and Hu & Ramachandran already report.
5. The AIME claim is unsupported: 0.84 points, one pair of models.
6. "KL falls every generation" and "D deterministic" are false.
7. Gen 1 and gen 2 are worse than or tied with Q_0, and "26.5%" is measured from a self-made bad start.
8. The AWQ-lite row may be fake-quant and over budget (needs verification).
9. One run, model, seed, budget and domain.
10. No held-out KL.
11. Cost is absent and large.
12. No Limitations section.

**Raise:**
- E4a within about 2% → Soundness 3.
- E2 from Q_0 plus a restricted solver, re-scored, with SelfQuant clearly ahead → Overall 3.
- Plus E3, gen-10 AIME with CIs, E4b/c and the text fixes → 3.5.
- 4 would also need a second model or domain with NL evaluation.

## R2, experiments

**Scores:**
- As it stands: Soundness 2.5, Excitement 3, Overall 2.5.
- If the plan completes with favourable results: Soundness 3–3.5, Overall 3.

**Weaknesses:**
1. The accuracy claim is unsupported (SE ≥ 1 point at n=60).
2. The solvers are strawmen. The final program is itself a fixed {3,4}×{32,64,128} GPTQ-Hessian knapsack, and a human-written version of it is the missing baseline.
3. evo is structurally handicapped: it moves 1–4 units by one level, so children differ from the parent at about the noise level. It is capped at 81 evaluations, while EvoPress relies on thousands, and the editor queries free proxy tables. All searches use one seed.
4. Compute is not matched; the batch wall time is not reported.
5. One run; gens 7–10 gain 0.1%, below the re-score noise.
6. Draft statements contradict the facts: bits, determinism, Q_0 in the prompt, and the RTN/GPTQ and 2–16-bit choices that are never used.
7. Math only, so ARR scope is at risk; 3-bit early layers may hurt non-math ability.
8. No component ablations.

**On the planned experiments:**
- E2 changes start, information access and evaluation count together.
- E4a confounds the prompt and the seed: split it into a same-prompt seed run and a neutral-prompt run.
- E4b is nearly clean. E4c removes measurement and the solver together, which is acceptable.

**Missing:**
- The fixed-code knapsack and a heuristic grid: the highest value per GPU-hour.
- Seeds for the searches, a proxy-informed evo, and a GPU-hour-matched point.
- Larger and broader accuracy evaluation, plus out-of-domain KL.
- A same-prompt replication.
- Optional: an archive with scores hidden, and Q_0 as the editor.

**Cut:** AIME for gen 1, gen 3, solver_default and tool_random.

**Code:** `damage_lookup` keys on (key, bits). If the Hessian table has several group sizes, the last one wins. Verify.

## R3, closest-work author

**Scores:** Soundness 2, Excitement 2.5, Overall 2, Confidence 4, Reproducibility 2.

**Weaknesses:**
1. No mixed-precision or search baseline. EvoPress (ICML'25) and AMQ (EMNLP'25) are published and required under H12. The loop is EvoPress's (1+λ) with only the proposer changed. AutoQS's random proposer gets 73.45 vs 73.85.
2. "Self" has no control. The decider is BF16, not the compressed model. CompressionBench's future-work item (the compressed model compresses next) is not done. loop.editor=current exists but is unused.
3. "No external help" is overstated: the prompt default is Q_0, plus the example and the prior; the tables and the knapsack are human-built; the prompt is not in the appendix.
4. Accuracy is unsupported, and W4 has no headroom.
5. One run; selection and reporting share the same 256 traces; "deterministic" is false.
6. "26.5%" is measured from a self-inflicted start.
7. 3.88 bits.
8. No analysis of what was found.
9. No cost.
10. No Limitations section. The arXiv v1 and the overlapping-author SelfWrite (same loop skeleton) must be disclosed and differentiated.

**Novelty diff:**

| contribution | verdict |
|---|---|
| C1 setting | holds narrowly; reword: not "the compressed model", not "no external help" |
| C2 method | largely done as components (EvoPress loop, AutoQS group sizes, QDA KL, APQF tables); new: per-module bits plus the joint space plus packed validity; reword as a combination |
| C3 results | does not hold without baselines |

"Self" is nominal. To make it substantive, any of:
- (a) editor swap;
- (b) approaching a frontier agent;
- (c) the quantized incumbent as editor;
- (d) evidence that the reasoning, not the tools, makes the gain.

**Raise:**
- E2 from Q_0 clearly better, plus E4a, E3, Limitations and cost → 2.5–3.
- Plus E4b/c, a fair knapsack, CIs and broader benchmarks, W3 → 3–3.5.
- Plus an editor-swap control or the incumbent as editor → 3.5–4. Otherwise retitle as "a local open model with no stronger model suffices" and drop "self-improvement".
