# RUNBOOK: rchain (recursive self-write chain, Qwen3.5-9B, fixed 32,768-token budget, 8 x H800)

Each generation g: the current model M_g answers its screen role (diagnosis, 4 samples per item at 32k), writes 8
candidate edits in thinking mode (lora_code sessions-only launch; with the probe switch on, up to 3 closed-loop probes
per session on 48 screen problems), the candidates are filtered (probe dC rank, >= 1 editor candidate kept), the top 3
are gated on a fresh fold of 300 held-out problems, the best accepted edit is merged and the merged model writes
generation g + 1. The chain stops after 5 generations, after 2 consecutive empty generations, or when the folds run
out. The final evaluation (once) compares M_final, the selection-matched control R_sel, the path-matched control
R_final and M_0 on the final role in ONE concurrent stage. A reporting-only AIME 2024 / 2025 benchmark follows (math).

Merges are FROM M_0 (rse/rchain/merge.py): the checkpoint of generation g + 1 is bf16(fp32(W_0) + sum of ALL accepted
deltas B_k A_k), one rounding from M_0, never a merge on an already-rounded checkpoint. Each delta is a fixed matrix
(constructed from M_k's weights, but stored as B_k A_k), so summing the deltas on W_0 is exact; the merged M_final
equals the final's stacked adapters on M_0 up to that one rounding.

Math runs first and needs no TACO or LiveCodeBench file. Code needs the TACO screen (taco_00_prepare.sh) and the code
folds (rchain_taco_folds.sh).

## 0. Environment (every command)

```bash
cd <repo>                                   # branch rse/iter2
export RSE_MODEL=qwen3.5-9b MODELS_DIR=~/models RSE_GPUS=0,1,2,3,4,5,6,7
export RSI_PYTHON=~/venvs/rsi-gpu/bin/python
export RSE_RCHAIN_DOMAIN=math               # or code
# optional: RSE_RCHAIN_OUT=<chain dir>  (default experiment_records/rse_rchain/<domain>/qwen35-9b)
# optional: RSE_RCHAIN_SESSION_GPUS=0,1,2,3,4 RSE_RCHAIN_PROBE_GPUS=5,6,7 (the default split)
# session memory (UNMEASURED; printed and checked at prepare, refused when the plan does not fit the card):
#   RSE_RCHAIN_TOOLS_ON=replicas (default) | train     where the white-box tool workspace (~28 GiB est.) lives
#   RSE_RCHAIN_SESSION_VLLM_GIB=<GiB>                  vLLM budget per session replica (default 38 with tools on the
#                                                      replicas, 60 with tools on the train GPU)
```

Keep `RSE_GPUS` identical for every command of a chain (a scoring stage's item -> replica layout is frozen).
`RSE_B32_CONCURRENCY` overrides the b32 serving plan (math 40 / code 36 requests per replica at 32k), required on
another card than the 79.6 GiB H800.

### Method switches (locked into the chain lock at prepare; recorded in every generation lock and every record)

| env | values (default first) | meaning |
|---|---|---|
| `RSE_RCHAIN_PROBE` | on, off | off = open loop: no api.probe tool, the editor is told so; the filter script-probes every built candidate ("script probe") |
| `RSE_RCHAIN_EXPERIENCE` | notes, raw | notes = model-written notes of the previous generation; raw = the full raw practice history (programs, traces, per-candidate probe / filter / gate facts, seeds and randoms included) |
| `RSE_RCHAIN_LENGTH_FILTER` | off, on | every candidate gets `would_reject_length` (probe dLen > +1,500); rejected only when on |
| `RSE_RCHAIN_SEEDS` | off, gen1, all | scripted seed edits (SD_t01..05) |
| `RSE_RCHAIN_PRIOR` | off, on | every iter-1-derived content (the prior note N_0, the measured facts, the C1 recipe, the probe-noise figures) reaches the editor only with on; off = none of it (tested: `test_prompts_follow_the_switches`) |
| `RSE_RCHAIN_BASELINE` | on, off | the recipe SD_t02 scored as its own adapter `BL_SD_t02` at the generation-1 gate, in the final and in the AIME bench (never merged, never accepted; not gated after generation 1). Cost: ~+1.6 GPU-h at the generation-1 gate, ~+5 GPU-h in the final, ~+2.8 GPU-h in the bench |
| `RSE_RCHAIN_GATE_ALL` | auto, on, off | auto = on at generation 1, off afterwards. on = every built guard-passing candidate is scored at the gate (analysis only: only the pre-frozen probe top-3 can be accepted or reach the experience); readout `gate.json:gate_all` (probe-vs-gate Spearman, top-3 vs rest, acceptable outside the top-3) |
| `RSE_RCHAIN_GATE_RANDOMS` | off, on | off = the matched randoms are built and stored but NOT scored at the gates ("randoms not scored at this gate"); R_sel then uses each accepted generation's PROBE-selected random (the filter script-probes the gated candidates' randoms on the probe subset, best probe dC). on = randoms gated, R_sel = gate-best randoms. The final scores both random controls either way |

Chain defaults: probe on, experience notes, prior off, seeds off, baseline on, gate randoms off, gate_all auto. Fork
arm overrides apply only inside the fork's arms; the generations after a fork use the chain switches (tested in the
e2e `fork3r`). The experience arms get the same history dir (every earlier candidate: program, aggregate feedback and
attribution card, plus the ledger) and the same summary budget; only the summary differs (raw: the two best programs;
notes: the model-written notes). Every editor / notes-writer sentence about the probe, gate randoms, the length filter,
seeds and the top-K is generated from the switches.

The task definition (objective, the 32k budget, strict grading) is stated to the editor in every arm. The probe result
includes the length fields (dLen, se_dLen) whenever the probe is on.

### The editor's diagnosis material (every arm, every switch setting)

For each screen item: the prompt and gold answer; per sample the score, extracted answer, finish reason, length and
where it was cut (`api.screen_results`); the full text of each of its own sampled answers, thinking included
(`api.screen_output`); activations and SVD through the white-box tools (`api.acts(source='own')`, ...); the strict
diagnosis table (`gens/gNN/diagnosis.json`); from generation 2 on the DIAGNOSIS DELTA (`gens/gNN/diagnosis_delta.json`,
built by the script at freeze from screen-role health samples only, sealed in frozen.json): per screen item C / W / T
before and after, per-sample flips (T->C, C->T, W->C, C->W, W->T, T->W; sample j of both models shares its decoding
seed), the change of mean generated length, aggregate totals, versus the previous generation and cumulatively versus
M_0; and the practice history (raw or notes, by switch).

## 1. Math: exact server sequence

```bash
# item files of E_a (already there from b32; else: $RSI_PYTHON -I rse/cli.py export-items)
$RSI_PYTHON -I rse/rchain/cli.py calibrate --domain math       # CPU: null replay (false-accept rate K=3/8) + power
bash scripts/rse/rchain_smoke.sh                      # FIRST GPU step (~20 GPU-h): own dir <chain>_smoke, screen items
                                                      # only; writes <chain>/smoke.json (measured throughput)
RSE_DRY_RUN=1 bash scripts/rse/rchain_00_prepare.sh   # every check, the switches, the session memory plan, estimates
bash scripts/rse/rchain_00_prepare.sh                 # fold + G_final items exported (CPU), view, chain lock (~2 min)
RSE_DRY_RUN=1 bash scripts/rse/rchain_gen.sh          # the generation-1 estimate, stops before the GPU
RSE_RCHAIN_UNTIL=freeze bash scripts/rse/rchain_gen.sh  # optional: guard + health + freeze only (~6 GPU-h)
bash scripts/rse/rchain_gen.sh                        # generation 1 end to end (resumable: rerun after any stop)
$RSI_PYTHON -I rse/rchain/cli.py calibrate --domain math --g 1   # null replay on generation 1's diagnosis
$RSI_PYTHON -I rse/rchain/cli.py decide --domain math --g 1      # FIX IMPLEMENTATION / CHANGE METHOD / FORK / STOP
$RSI_PYTHON -I rse/rchain/cli.py pack --domain math --g 1     # -> <chain>/pack_g01.tar.gz (decision.json inside)
```

STOP after generation 1 and send the pack back (section 5). After it is reviewed:

```bash
# generation 2 as a 3-arm FORK (B: probe off + raw, P: probe on + raw, F: probe on + notes), F continues the chain
RSE_DRY_RUN=1 bash scripts/rse/rchain_fork.sh         # the fork estimate
bash scripts/rse/rchain_fork.sh                       # shared lock/guard/health/freeze, then arms B, P, F one after
                                                      # another, ONE joint gate, gens/g02/fork_report.md, F's merge
$RSI_PYTHON -I rse/rchain/cli.py pack --domain math --g 2     # SEND THIS BACK (arms/*, fork_readout.json included)
bash scripts/rse/rchain_loop.sh                       # generations 3..5 (arm F's line) until the stop rule
bash scripts/rse/rchain_final.sh                      # the final evaluation (once, after the chain stopped)
RSE_RCHAIN_BENCH_GENS=on bash scripts/rse/rchain_bench.sh   # AIME24 / AIME25 avg@16, pass@16 (reporting only)
$RSI_PYTHON -I rse/rchain/cli.py prune --domain math  # list superseded merged checkpoints (add --apply to delete)
```

Fork options: `RSE_RCHAIN_FORK_ARMS` (default `B,P,F`, or `X:probe=on,experience=raw;Y:...`),
`RSE_RCHAIN_FORK_CONTINUE` (default `F`), `RSE_RCHAIN_FORK_GATE_RANDOMS` (default: the chain's gate_randoms; with off
the readout's "beats its matched random" is "not measured"), `RSE_RCHAIN_FORK_CONCURRENCY` (joint gate requests per
replica; UNMEASURED default 0.75 x the chain value when > 9 adapters are served). The arms share the parent model, the
screen diagnosis (+ delta), the gate fold and the frozen H / V; they differ only in their switches. Every arm's
filter is sealed and bound in the generation lock with the joint layout BEFORE any gate sample exists; no arm runs
after the gate. Readout per arm: per-allocated-session mean gate dC_H (build failures, caps, withdrawals and guard
rejections count as zero updates, listed by reason), harmful share (dC_H < -3), share beating its matched random
(gate randoms on only), best candidate, probes used, first-draft vs final-submission probe; paired arm differences
with by-item bootstrap 95% intervals.

`rchain_gen.sh` runs exactly one generation (default: the next one; `RSE_RCHAIN_GEN=N` names it). Every sub-step is
resumable: done steps are verified by hash and skipped, an interrupted scoring stage continues its job dirs, finished
probes are reused (a FAILED probe result is recomputed), a live probe service is stopped whenever a generation command
exits.

## 2. Code

```bash
bash scripts/rse/taco_00_prepare.sh                   # T_S (if not done for b32)
bash scripts/rse/rchain_taco_folds.sh                 # code gate folds + their reference check (CPU + grader sandbox)
export RSE_RCHAIN_DOMAIN=code
bash scripts/rse/rchain_00_prepare.sh                 # runs evallib's Docker sandbox preflight on T_S
bash scripts/rse/rchain_gen.sh                        # then pack, fork, loop, final as for math (no AIME bench)
```

LiveCodeBench (L_E) is used only by the final evaluation (code final role; untouched by iter-1).

## 3. Cost (ALL UNMEASURED until the smoke and generation 1 measure them)

Priors: 2,500 completion tokens / s per replica (x 0.75 with > 9 LoRAs per replica), mean 14k (math) / 18k (code)
generated tokens per sample at 32k (AIME: 20k), H share of a fold ~0.45 (H ~135, V ~165 of 300); one script probe
~0.6 GPU-h. "GPU-h" = the sum over parts of GPUs used x wall; "machine-reserved" = 8 x wall clock of the node (the
parts run one after another; idle GPUs of a part count). Current defaults (probe on, notes, gate randoms off, baseline
on, gate_all auto, parallel warm-up and server reuse on):

| step (math) | arithmetic | GPU-h | machine-reserved h |
|---|---|---|---|
| smoke (own dir, before prepare) | guard 1.5 + short session launch 8 x (25 + ~20 min) + 1 probe + 5-point concurrency sweep 5 x 20 x 2 x 25 = 5,000 samples x 1.33 + one scoring cold start | ~20 | ~20 |
| generation 1 (all scored + baseline) | guard 1.5 + health (279 + 300) x 4 = 3.6 + sessions 8 x 3.25 = 26 + filter 3.3 + gate H 135 x (16 + 8 x 8 + 8) + V 165 x 10 x 4 = 18,480 samples x 1.33 = 38.3 + merge / notes 0.8 | ~73.5 | ~84.6 |
| continued generation (top-3, no baseline) | as above with gate H 135 x (16 + 3 x 8) + V 165 x 4 x 4 = 8,040 samples = 12.5 | ~47.7 | ~58.8 |
| 3-arm fork (generation 2) | shared 5.1 + arms B 20.6, P 29.3, F 29.3 + joint gate of 24 candidates (H 135 x 208 + V 165 x 25 x 4 = 44,580 samples x 1.33) 92.5 + 0.8; pre-warm overlaps the filters of B and P with the next arm's session side | ~177.6 | ~184.8 |
| final | 300 x 4 + H 135 x (16 + 4 x 8) + V 165 x 5 x 8 + merged-vs-stacked check 48 x 4 x 2 = 14,664 samples x 1.3 + 0.5 | ~30.2 | ~30.2 |
| AIME bench (5 models) | 5 x 60 x 16 = 4,800 samples x 20k tokens x 1.3 | ~13.9 | ~13.9 |
| + each intermediate M_g in the bench (BENCH_GENS=on) | 60 x 16 x 20k x 1.3 / (2,500 x 3,600) | +2.77 | +2.77 |

Plan "smoke, g1, fork at g2, g3-g5, final, bench": 20 + 73.5 + 177.6 + 3 x 47.7 + 30.2 + 13.9 = ~458 GPU-h math,
~510 machine-reserved hours (UNMEASURED). `$RSI_PYTHON -I rse/rchain/cli.py estimate --domain math --what
gen|chain|fork|final|bench|smoke [--g N]` prints the numbers (with the gate arithmetic and the machine-reserved hours)
for the current switches; `rchain_gen.sh` prints the estimate of the generation it runs. Once `<chain>/smoke.json`
exists (real smoke) its measured multi-LoRA throughput replaces the prior. Measured values: `<chain>/gpu_hours.tsv`,
every stage's `throughput.jsonl` (with the server reuse decision) and `score_meta.json` (order policy, servers).

Throughput settings (review item 12; none changes sampling, seeds, pairing, the item -> shard map, the scored
adapters or what an editor sees):
- `RSE_RCHAIN_PARALLEL_WARMUP=on|off` (on): the probe service and the editor side warm up at once; the proposals start
  at a barrier (`sessions/barrier.json`); in a fork the next arm's session side warms up during the previous arm's
  filter (its probe service starts when that filter is done; the probe GPUs are charged from then on).
- `RSE_RCHAIN_REUSE_SERVERS=on|off` (on): one server set for gate H -> V, the joint fork gate H -> V and the final's
  selection -> H -> V -> stacked screen check; every stage keeps its record, digest check and guard; any difference in
  checkpoint, tokenizer, rank, max LoRAs, flags, GPU order or a loaded LoRA's digest restarts (math scorer only).
- `RSE_RCHAIN_LENGTH_ORDER=on|off` (on): math scoring submits items longest-expected-first (frozen health / selection
  mean lengths); recorded as the stage's `order_policy`.
- `RSE_RCHAIN_FORK_CONCURRENCY=measured`: the joint gate (and a > 9-LoRA gate) uses the smoke's recommended
  concurrency; otherwise the locked default. The chosen value is frozen in the generation lock before the gate.
- Later options (NOT done): moving math grading off the generation event loop, sharing the editor-visible screen
  baseline across fork arms, raising the online probe concurrency, cross-shard rebalancing, changing max-model-len,
  n per request or prefix-cache settings.

## 4. Disk

Every merged checkpoint `gens/gNN/model/qwen3.5-9b_rchain_<domain>_gNN/` is a derived cache: rewritten shards only when
the chain dir lies on the filesystem of M_0 (unchanged shards are hard links), else ~19 GB. The record (`<chain>/edits/`:
the fp32 LoRA factors of every accepted edit, its matched random and its selected random) is the source of truth and is
small. Default: keep every checkpoint (~19 GB x accepted generations at most); after each merge the step prints the
reclaimable size; `cli.py prune --apply` (or `RSE_RCHAIN_PRUNE=1`) deletes the superseded ones (every merged checkpoint
but the newest, which the next generation or a fork's arms serve), logged in `<chain>/logs/prune.jsonl` (then ~2 x 19
GB at most). `cli.py rebuild --k K` regenerates M_K from M_0 + the record and verifies its fingerprint.

## 5. What to send back after generation 1 (and after the fork)

`<chain>/pack_gNN.tar.gz` (`cli.py pack --g N`): filter.json (ranked rows: kind, dC, dT, dLen, se_dLen,
would_reject_length, seed_like, probe_readout, guard, eligible; probe_selected_random), probe/results/*.json, gate.json +
report.md (candidates, randoms_scored, aa_noise = the A/A zero-vs-zero readout, baseline, best_random_row with its
construction), accept.json, model.json (merge_from M_0, parts, max_realised_rel_err, warning), diagnosis.json,
diagnosis_delta.json, cards (ledger with the gate A/A line), seeds.json, experience/inputs.json, locks, state, logs,
gpu_hours.tsv; for a fork also fork.json, fork_readout.json, fork_report.md and arms/*/(run_lock, filter, inputs,
phase, probe results). Also send the measured session-replica memory (nvidia-smi during the session phase).

## 6. Exit codes

0 ok | 1 refusal / failure (read the message) | 2 a scoring stage or a script probe ended incomplete (rerun the same
command) | 3 environment / preflight refusal (e.g. the session memory plan) | 4 an earlier step or generation is
missing | 5 the probe service did not become ready or died | 6 the chain dir is busy | 8 the stop rule is reached |
9 a GPU step without visible GPUs.

## 7. Decision rules (fixed in the chain lock)

- Gate on fold G_g: H_g (>= 1 non-C among 4 zero selection samples) and V_g frozen before any candidate is scored; on
  H_g pooled zero reference zT + zC (16 samples), each candidate 8 (and its random 8 when gate randoms are on); V_g 4
  per item for every adapter and a zero adapter. Accept the candidate with the largest dC_H iff dC_H > 0, one-sided
  80% lower bound > 0 and one-sided 90% lower bound of dC_V > -3 points (deliberately lenient).
- A/A noise diagnostic at every gate (never used for selection): zT vs zC (8 vs 8 samples per H item) with the same
  bootstrap. It is NOT a false-accept rate (one draw, no max over K): the false-accept rate comes from the CPU null
  replay (`cli.py calibrate`: shared reference of 16, candidates of 8, best of K = 3 / 8, H / V split from 4 selection
  samples, V guard; per generation and P(>= 1 in 5 generations)). `decide` flags a zero-vs-zero difference above the
  calibrated 99% bound as FIX IMPLEMENTATION.
- Filter: eligible = built, guard pass, a successful probe of exactly the submitted edit (else one script probe), and
  (length filter on) probe dLen <= +1,500 tokens; top 3 by probe dC with >= 1 editor candidate kept.
- Final (math role G_final: 300 items never scored by iter-1 or rchain; E_a / E_b are development sets): PRIMARY =
  equal-item-weight dC over all 300 items (H + V), paired by item, by-item bootstrap, the same 8 samples per model on
  blocks 2-5 (selection blocks 0-1 never in the estimate); pass = one-sided 97.5% lower bounds of dC(M_final - M_0) > 0
  AND dC(M_final - R_sel) > 0 AND the V non-inferiority check (one-sided 95% lower bound of dC_V > -3). dC_H, dC_V, dT,
  dW and length are secondary. A missing R_sel part, or an unusable M_final / R_sel, is UNDECIDABLE (no substitution by
  R_final). The final evaluates stacked adapters on M_0; the merged-vs-stacked check (screen probe subset, paired seeds;
  dC, dT, dLen) is reported in final.md (`cli.py merged-check` standalone). Power: `cli.py calibrate` prints the MDE.
- Fork readout: per-session points (dC over all items and dC_H; zero updates as 0 with reasons), two-level bootstrap
  over sessions (paired by thread = editor seed, checked equal across arms) and items; pre-registered contrasts P-B and
  F-P; module-3 analysis (probe top-3 vs all 56 random triples).
- `decide --g 1` (printed, written to gens/g01/decision.json, in the pack): FIX IMPLEMENTATION if a gate stage's items
  / blocks / digests / H-V / thresholds differ from the lock, an infrastructure error became a zero update, or the A/A
  difference exceeds the calibrated 99% bound; CHANGE METHOD (hold the fork) if < 4 of 8 sessions built a guard-passing
  candidate, < 4 sessions got editor probe feedback, or (all scored) a candidate outside the top-3 satisfies the rule
  while no top-3 candidate does; STOP after one pilot retry (`--retry`) with a change-method condition, or when the
  measured cost exceeds `RSE_RCHAIN_BUDGET_GPU_H`; otherwise FORK AS PLANNED (an empty generation does not block it).
- AIME bench: reporting only (30 + 30 problems, 16 samples each); disjoint from screen / folds / G_final by id and
  normalised text (refused otherwise); never read by the editor, probe, notes, gate or any selection (access guard,
  chain-lock field `rchain_bench`). The strict claim rests on G_final.

## 8. Laptop tests

```bash
python3 -m pytest rse/tests/test_rchain_*.py -q --basetemp=<scratch dir>
RSE_OUT_BASE=<dir> bash scripts/rse/rchain_mock_e2e.sh all   # smoke, chain3, twoempty, code1, fork3, fork3r
```
