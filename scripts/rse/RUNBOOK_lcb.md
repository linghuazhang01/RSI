# RUNBOOK: iter-2 v3 LiveCodeBench run on the GPU server (steps 00-04)

Plan: `research-plan/iter-2/plan-v3-livecodebench.md` (the block "修订 v3.1" overrides the rest). One cap, 80k =
81,920 tokens. Roles: L_T sealed (never read), L_S construction, L_E evaluation. This file is the operator sequence.
Design details: `scripts/rse/README_lcb_stage.md` (steps 02-04) and the module docstrings of `rse/lcb/*.py`.

**Hardware: 8 x H800 (80 GB each, GPUs 0-7), one whole node.** Model Qwen3.5-9B bf16 (~18 GB of weights), one vLLM
replica per GPU. The scripts were first written for 7 x B300 (~270 GB cards); section 5 lists what changed. None of
the H800 numbers below has been measured yet: every GPU-hour figure is an a-priori estimate until the health stage has
run.

## 0. Before the first command

The B300 version of the LCB code is on `origin/rse/iter2` (commit dc5a1c7). The 8 x H800 adaptation (this runbook,
`scripts/rse/lcb_*.sh`, `rse/lcb/{build,cli,config,health,score,stage}.py`, `rse/i2/train.py`,
`lora_code/primitives/train.py`, the tests) is uncommitted in the laptop worktree until the user commits and pushes
it; the server must run the commit that contains it (with dc5a1c7 alone, prepare locks 64 requests per replica).

```bash
git clone <repo> RSIModelEdit && cd RSIModelEdit && git checkout rse/iter2
bash eval/setup_env.sh                 # third_party checkouts at their pins (LiveCodeBench 28fef95e...) + eval venv
# GPU venv with vLLM etc. (the one the iter-1 runs used); the scripts default to ~/venvs/rsi-gpu/bin/python
```

### Environment variables (set in the shell or tmux session that runs every step)

| variable | value | why |
|---|---|---|
| `RSI_PYTHON` | `~/venvs/rsi-gpu/bin/python` (default) | the GPU venv |
| `RSE_MODEL` | `qwen3.5-9b` (default) | model key; checkpoint and tokenizer resolved by `rse/cli.py resolve-model` |
| `RSE_GPUS` | `0,1,2,3,4,5,6,7` (default in `lcb_common.sh`) | physical nvidia-smi indices, one vLLM replica per GPU; keep the same ordered list for the whole run (each scoring stage freezes its item -> replica layout for it) |
| `CUDA_VISIBLE_DEVICES` | **unset** | the replicas set it themselves; a remapping list makes the GPU preflight exit 3 |
| `RSE_LCB_T1_GPUS` | unset (default: 2 on cards under 120 GiB, else 1) | GPUs the T1 training model is split across (build step only; 8 x H800: GPUs 0-1, C1 on 2-7) |
| `RSE_LCB_C1_GPUS_PER_REPLICA` | unset (default 1) | fallback only, when the C1 preflight runs out of memory: each C1 model split over 2 GPUs |
| `RSE_LCB_OUT` | default `experiment_records/rse_lcb/qwen359b` | the run dir; keep it the same for every step |
| `RSE_LCB_RAW_DIR` | default `data/raw/livecodebench` | raw release_v6 files (~4.49 GB) |
| `RSE_LCB_ITEMS_DIR` | default `experiment_records/rse_lcb_items` | exported L_S / L_E item files |
| `RSE_LCB_SANDBOX` | `docker` (default) | grader backend; `local` only by explicit choice; `fake` is refused outside mock |
| `RSI_SANDBOX_IMAGE` | `rsi-eval-sandbox:0.1` (default) | the grader image |
| `RSE_LCB_GRADE_PROCS` | **pin it**, e.g. `24` | grading pool size is part of the grader identity in the run lock; unpinned (a warning is printed), a resume on a node with another CPU count (or cpuset) fails the lock. 24 assumes >= 48 usable CPUs and >= ~400 GiB RAM (8 GB Docker memory limit per worker); prepare prints the node's CPUs / RAM next to it |
| `RSE_LCB_CONCURRENCY` | **leave unset** | requests per replica; prepare sizes it for the card (24 on an 80 GB H800) and locks it; set later only to exactly the locked value |
| `RSE_LCB_GPU_USED_MAX_MIB` | `2048` (default) | the GPU preflight calls a card with more memory in use busy |
| `RSE_LCB_PROBE_S` | `30` (default) | vLLM /metrics sampling interval |
| `RSE_N_BOOT` | `2000` (default; the real gate refuses fewer) | bootstrap resamples |
| `RSE_I2_ITER1_RUN` | optional: iter-1 run dir | only for the descriptive F1 candidate |

Never set on the server: `RSE_MOCK`, `RSE_LCB_MOCK_*`, `RSE_LCB_FAKE_DEPS`, `RSE_I2_MOCK_*` (the scripts exit 3).

Every new terminal / tmux window:

```bash
export RSE_MODEL=qwen3.5-9b RSE_GPUS=0,1,2,3,4,5,6,7 RSE_LCB_GRADE_PROCS=24
unset CUDA_VISIBLE_DEVICES RSE_LCB_CONCURRENCY
```

### Data fetch (once, CPU, network)

```bash
bash data/scripts/fetch_lcb.sh            # downloads test.jsonl, test2..test6.jsonl at the pinned revision, verifies sizes + SHA-256
bash data/scripts/fetch_lcb.sh --verify   # verify only
```

`lcb_00_prepare.sh` writes `data/processed/lcb_v6.jsonl` and `lcb_v6_tests_index.json` from the raw files
(`normalize_lcb.py`) when they are missing, and checks them when they exist.

### Docker sandbox image (once, and after any change of `eval/sandbox/inside_grade.py` or the LiveCodeBench pin)

```bash
docker build -t rsi-eval-sandbox:0.1 -f eval/sandbox/Dockerfile eval
docker image inspect -f '{{.Id}}' rsi-eval-sandbox:0.1
```

The grader refuses an image whose `testing_util.py` differs from the pinned host copy. The image id is written to
the run lock at prepare (`lcb_grader_image_id`) and checked by every scoring stage. **Rebuilding the image after
prepare makes later scoring stages refuse**: build it before step 00 and do not touch it during the run.

## 1. The sequence

Every script takes the per-run-dir lock `$RSE_LCB_OUT/.i2_lock` (one script at a time), writes `done/<step>.json`
after each step, logs to `logs/<step>.log`, and charges GPU steps (wall time x all 8 GPUs) to `gpu_hours.tsv`.
`RSE_DRY_RUN=1` runs every CPU check and stops (exit 0) before the first GPU step. Before every GPU step (also in a
dry run) `lcb_gpu_preflight` checks that every GPU of `RSE_GPUS` is listed by nvidia-smi and idle (<= 2,048 MiB in
use) and that `CUDA_VISIBLE_DEVICES` does not remap the indices; otherwise exit 3 within seconds.

| step | dry run | real | H800 GPU-h (a-priori estimate, NOT measured) | wall on 8 cards |
|---|---|---|---|---|
| 00 prepare (CPU) | `RSE_DRY_RUN=1 bash scripts/rse/lcb_00_prepare.sh` | `bash scripts/rse/lcb_00_prepare.sh` | 0 | minutes |
| 01 guard + health | `RSE_DRY_RUN=1 bash scripts/rse/lcb_01_health.sh` | `bash scripts/rse/lcb_01_health.sh` | guard ~1; health ~35-75 | ~5-10 h |
| 02 hard-check, calibrate, (s-extra), build | `RSE_DRY_RUN=1 bash scripts/rse/lcb_02_build.sh` | `bash scripts/rse/lcb_02_build.sh` | build ~16-20; s-extra (only if exit 7) ~0.5 x health | ~2-2.5 h build |
| 03 hard-freeze + eval | `RSE_DRY_RUN=1 bash scripts/rse/lcb_03_eval.sh` | `bash scripts/rse/lcb_03_eval.sh` | >= ~4.7 x health, i.e. ~165-350 or more; use the printed estimate | ~1-2 days |
| 04 gate (CPU) | — | `bash scripts/rse/lcb_04_gate.sh` | 0 | minutes |

Whole run without s-extra: roughly 220-450 H800 GPU-h (about 1.5-2.5 days of the node). H800 GPU-hours are not
B300 GPU-hours: a budget written in B300 GPU-h needs re-stating.

**Where these numbers come from (arithmetic; replace them by the measured health rate as soon as it exists).**
- Health stage: 582 items x 4 samples = 2,328 trajectories = 1,164 requests (n = 2 per request); on 8 replicas
  ~146 requests each, ~6 waves at 24 requests in flight. The 7 x B300 plan figure was 15-25 GPU-h at 64 requests
  (up to 128 running sequences) per replica.
- On H800 a replica runs at most 24 x 2 = 48 sequences. Decoding this model is memory-bandwidth bound: each step
  reads the weights (~17 GiB) plus the live KV of the running sequences (~20.7k tokens mean live context x 32 KiB per
  token, the serving_plan assumption). B300 (~8 TB/s) at 128 sequences: ~105 GiB per step -> ~9.3k tokens/s per GPU;
  H800 (3.35 TB/s) at 48 sequences: ~50 GiB per step -> ~3.1k tokens/s per GPU: ~3x fewer tokens per GPU-hour. If the
  B300 was partly compute bound at 128 sequences the ratio is closer to the dense-BF16 compute ratio (~2.3-2.5x).
  So health ~ (2.3 to 3) x 15-25 = ~35-75 H800 GPU-h, wall = GPU-h / 8.
- Eval: ~230 hard items x 48 = ~11,000 trajectories = ~4.7 x the health stage; the hard items' answers are probably
  longer than the average item, so >= 4.7 x the health GPU-h. `stage.py estimate` (printed before the server) scales
  the measured health tokens per GPU-hour by the expected tokens of the hard items: that number replaces this one.
- s-extra: 300 x 4 = 1,200 trajectories ~ 0.5 x health.
- Build: the B300 guess was ~1 h wall; T1 backprop and C1 forward passes are compute bound, and H800 has ~0.4x the
  B300's dense BF16 compute: ~2-2.5 h wall x 8 GPUs charged = ~16-20 GPU-h (the same unmeasured figure
  `stage.py estimate --what build` prints).
- Guard calibration: ~0.5 GPU-h on B300, so about 1-1.5 on H800.

**Which number is authoritative.** Before a GPU step: the `estimate` line the script prints (`stage.py estimate`,
from the health stage's measured tokens per GPU-hour; before the health stage there is only the plan's guess). After
a step: `gpu_hours.tsv` (wall x GPUs, including server start-up and grading tail) is the budget charge. The stage
ledgers (`<stage>/throughput.jsonl`, the `Cost` line of `analysis/health.md`) count generation only and are lower.

### Step 00: prepare (CPU)

Checks raw hashes (once; `RSE_LCB_REVERIFY=1` repeats), the normalisation, the split (`split --check`), exports or
syncs the item files (`export-items --sync`), runs the grader self-check on 20 problems in the Docker sandbox, then
writes the run lock (model fingerprint, tokenizer, grader identity incl. pool size and limits, image id, sets, tests
index, prompt format, concurrency for the detected card). **Run it on the GPU node** (it reads the card size).

Serving concurrency: with `RSE_LCB_CONCURRENCY` unset, prepare takes the smallest `memory.total` of the `RSE_GPUS`
cards from nvidia-smi and runs `rse.lcb.config.serving_plan`. H800 (81,559 MiB = 79.6 GiB): vLLM gets 0.95 x 79.6 =
75.6 GiB (`--rsi-gpu-memory-gib 220`, capped at 0.95 of the card); minus weights 16.8, LoRA slots 3, workspace 6 and
128 x 40 MiB linear-attention state leaves a KV pool of ~44.8 GiB = ~1.47M tokens at 32 KiB / token. 64 requests
(128 sequences) would need ~3.13M tokens at p99; 24 requests (48 sequences) need ~1.29M <= 0.9 x pool, so prepare
locks **24**. The script prints `serving concurrency prepare will use: 24 requests / replica (...)` before the lock
(also in the dry run) and `run lock: lcb_concurrency = 24 ...` after it; the values are in `run_lock.json`
(`core.lcb_concurrency`, `lcb_serving_plan`). If nvidia-smi gives no memory reading and `RSE_LCB_CONCURRENCY` is
unset, the script (and prepare itself) refuses instead of locking the large-card 64. The concurrency is batching
only (result-neutral), but it is fixed for the health stage once locked; every later scoring launch also refuses
cards of another size than the one the lock was sized for (one card model per run dir).

Grading pool: the script prints `grading pool: N workers (pinned / derived, NOT pinned); usable CPUs ...; RAM ...`
and warns when N exceeds the usable CPUs or N x 8 GB exceeds half the RAM (CPU contention turns into time-limit
verdicts; the isolated re-run counts in health.md show how many). The pool size is locked here too.

Check after:
- `analysis/grader_selfcheck.json`: `"all_agree": true`, `faults` 0, both `fault_checks` say `fault (ok)`,
  `hidden_tests_loaded` > 0.
- `logs/lcb_split_verify.json` ok; `run_lock.json` core has `lcb_grader_image_id` (not null), `lcb_concurrency`,
  `tokenizer_sha256`, and `lcb_split_prepare`.
- The printed / locked concurrency is 24 on H800. If it is 64, the run dir was prepared from an older commit or on
  another card: stop, use a new `RSE_LCB_OUT` on the right commit (changing the value in an existing run dir is
  refused, by design). `RSE_LCB_CONCURRENCY` given explicitly to an existing lock must equal the locked value.

### Step 01: guard calibration + health (GPU)

Guard v3 calibration of this run, then the zero adapter on L_S u L_E (4 samples per item, seed blocks 0-1, 80k),
graded inline, vLLM /metrics sampled. Then `health-report` and `health-gate`. The script prints the plan line
(`2,328 trajectories ... on 8 replicas, 24 requests in flight per replica`) and the GPU preflight line
(`8 x NVIDIA H800 (81559 MiB), idle`) before the first GPU step. Expect ~5-10 h wall (unmeasured).

Check after:
- `guard/guard_stability.json`: `stability_pass` true.
- `health/score_complete.json` exists; `analysis/health.md`: the gate table, the line `HEALTH GATE: PASS`,
  `Serving probe` (KV usage p95, preemptions), `EVAL CONCURRENCY` recommendation, grading faults 0, isolated
  time-limit re-runs (how many verdicts CPU contention changed).
- `health/gate.json`: `pass`, `W_share` (>= 15%), `T_share` (<= 5%), `n_hard` (>= 80).
- `analysis/health_w_audit.jsonl`: the 30 W items for the **manual** grading-defect audit (<= 10% defects). This
  audit is not automated; do it before step 02.
- `Serving probe` on H800: KV usage p95 and preemptions at 24 requests. Preemptions do not change results (vLLM
  recomputes), they only cost time. The `Cost` / `Efficiency` lines are the measured H800 rate: from here on use
  them, not the table in section 1.
- Optional: if the probe recommends a different eval concurrency, apply it once before step 03:
  `$RSI_PYTHON -I rse/lcb/cli.py set-eval-concurrency --run-dir $RSE_LCB_OUT --value N --reason '...'`. The
  recommendation never raises the value without a KV-usage reading; it can raise above 24 on H800 only if the
  measured KV use leaves room (it is capped at 85% projected KV p95). Be conservative with a `raise`: the health
  probe measures a mixed-difficulty set, items are dispatched longest-first (the first wave holds the longest items
  and their correlated n = 2 siblings), and eval runs on the hard set only, whose trajectories are longer than the
  health average, so eval's KV use at the same concurrency is higher than the probe saw. Prefer keeping 24, or a
  raise well below the recommended value; a KV p95 of 0 with sequences running is not a reading (no raise).

#### When the health gate fails (the script exits 5; nothing later may run; build and every stage step refuse in code)

- **Hard count < 80 only**: the one-time rebalance (allowed once, before any construction, only for a short hard set):
  ```bash
  # the exact command is printed in analysis/health.md ("Rebalance suggestion"); preview first:
  $RSI_PYTHON -I rse/lcb/cli.py rebalance --run-dir $RSE_LCB_OUT --k K --direction S_to_E --reason '...' --dry-run
  $RSI_PYTHON -I rse/lcb/cli.py rebalance --run-dir $RSE_LCB_OUT --k K --direction S_to_E --reason '...'
  bash scripts/rse/lcb_00_prepare.sh     # item files of the new split (already re-exported; this verifies them)
  bash scripts/rse/lcb_01_health.sh      # the complete health stage is NOT re-sampled; report + gate recomputed
  ```
  Check `"hard_moved"` in the suggestion against `"hard_short_by"`: the suggested k is chosen from the expected hard
  rate, and the moved contests can carry fewer hard items (a mock run moved 6 for a shortfall of 9). If the gate
  still fails on the hard count after the rebalance, there is no second rebalance: accept the short hard set
  (below) or stop.
- **W < 15% or T > 5%**: plan v3.1 says stop (another problem set or cap). Going on is the user's decision, recorded:
  ```bash
  $RSI_PYTHON -I rse/lcb/cli.py health-gate-override --run-dir $RSE_LCB_OUT --accept W,T,hard --reason 'user decision ...'
  bash scripts/rse/lcb_01_health.sh      # now exits 0 ("OVERRIDDEN")
  ```
  `--accept` must name every failed rule. The override is valid only for this health stage and split, is written
  to `health/gate_override.json` and the run lock, and also counts as the short-hard acceptance at hard-check.
  Equivalent env switches at step 02 (also recorded in the run lock, and honoured by steps 03-04 without the env):
  `RSE_LCB_ACCEPT_HEALTH_GATE=1` (any failed rule), `RSE_LCB_ACCEPT_SHORT_HARD=1` (a hard-only failure). Prefer the
  CLI override: it carries the reason.

### Step 02: hard-check, calibrate, (s-extra), build (GPU)

Check after:
- `hard/check.json`: `ok` true (or `accepted_short` true by an explicit acceptance).
- `calibration/calibration.md`: the detectable gain at the measured W / T shares and the hard-set size. If 8/8/16 is
  not enough, set `RSE_LCB_COUNTS='{"cand_samples": .., "random_samples": .., "ref_samples": .., "ni_margin_points": ..}'`
  before step 03 (it is recorded in the run lock before the first evaluation trajectory).
- Exit 7: fewer than 20 mixed L_S items. Rerun with `RSE_LCB_S_EXTRA=1 bash scripts/rse/lcb_02_build.sh`.
- `build/candidates.json`: rows T1, R-T1, C1, R-C1 (status ok / failed / not built with a reason), `schedule`
  (concurrent T1 || C1 or serial; `t1_devices` = `["cuda:0", "cuda:1"]` and `c1_devices` = cuda:2-7 on 8 x H800),
  `material.t1_skipped`, `material.health_gate`. `build/<cand>/build_record.json` per candidate; T1's `train.preflight`
  and C1's preflight record give the longest text's token count and the peak GPU memory per card. A T1 module with
  ||dW|| = 0 stops the build (`BuildInfraError`): fix, then rerun (finished candidates are kept). If the concurrent
  build misbehaves: `RSE_LCB_BUILD_SERIAL=1`.
- Device layout on 8 x H800 (result-neutral: same texts, order, seeds, steps): T1's model is split evenly layer by
  layer over GPUs 0-1 (one 80 GB card does not hold the backward pass through an ~82k-token text: weights 18 GB +
  ~21.5 GB of stored layer inputs + one recomputed layer ~36-39 GiB, the independent audit's conservative estimate).
  On 2 cards that is still ~60-70 GiB per card (more reserved than allocated once the allocator fragments over the
  2k-82k-token texts; `lcb_02_build.sh` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for the build step
  unless it is already set), so `RSE_LCB_T1_GPUS=3` may realistically be needed. C1 runs one whole model per card on
  GPUs 2-7. Both start with a preflight forward (+ backward for T1) pass on their longest text, so an out-of-memory
  failure shows within minutes; see section 2.

### Step 03: hard-freeze + eval (GPU)

`RSE_DRY_RUN=1` prints the estimate and stops before hard-freeze (nothing written). The real run freezes the hard
set (`hard/frozen.json`), then evaluates T1, R-T1, C1, R-C1 and the two zero adapters zT, zC on it at 80k.
Check after: `eval/score_complete.json`, `eval/counts.json`, grading faults 0 in the ledger close entries,
`eval/metrics_probe.jsonl` (preemptions). If neither candidate was built, eval is a no-op and step 04 reports
`no_usable_candidate`. The eval replicas serve up to six adapters (T1, R-T1, C1, R-C1 and the zero adapters) next to
the guard adapter at the same 24 requests (or the recorded `lcb_concurrency_eval`); this is the longest step on H800.

### Step 04: gate (CPU)

`analysis/gate.json` and `analysis/report.md`: run verdict `pass` / `reject` / `reject_partial` / `unresolved` /
`no_usable_candidate`, per candidate the 97.5% bounds of L, dC vs the matched random, dT, the time-limit re-run
counts. A `pass` means: stop and ask the user before anything else.

## 2. Out of memory or a crash, per step

| step | symptom | what to do |
|---|---|---|
| any GPU step | exit 3 from the GPU preflight (busy card, missing index, `CUDA_VISIBLE_DEVICES`) | free the card / unset the variable, rerun the same script; keep `RSE_GPUS` unchanged |
| 01 guard / health, 02 s-extra, 03 eval | vLLM fails at start-up with "not enough free memory" / "No available memory for the cache blocks" | another process took memory after the preflight: free the card, rerun (resume). If it repeats on idle cards, the 0.95 memory budget is too high for this driver / vLLM build: report it (a code change of the server memory budget, not an env switch) |
| 01 health, 02 s-extra, 03 eval | many preemptions in `metrics_probe.jsonl` / `Serving probe` | results are unchanged (vLLM recomputes), only slower. Health: let it finish. Eval: `set-eval-concurrency` with the probe's recommendation before step 03 |
| 01 health, 02 s-extra, 03 eval | a replica dies with CUDA out of memory mid-stage | rerun the same script: the stage resumes its job dirs. If it dies again at the same point: eval -> lower `set-eval-concurrency` before the eval stage has a stage record (afterwards fixed); health / s-extra -> the concurrency is locked: a lower value needs a new `RSE_LCB_OUT` prepared with `RSE_LCB_CONCURRENCY=16` (the partial health samples of the old run dir are not carried over: a user decision) |
| 02 build, T1 | `T1 preflight: out of GPU memory on the longest training text (N tokens)` within minutes | `RSE_LCB_T1_GPUS=3` (or 4) `bash scripts/rse/lcb_02_build.sh`; C1 then gets the remaining 5 (4) cards. Finished candidates are kept |
| 02 build, T1 | `T1 preflight: non-finite loss ... (with the model split across GPUs: try RSE_LCB_T1_GPUS=1)` | `RSE_LCB_T1_GPUS=1` (one card; may then run out of memory, report both outcomes) |
| 02 build, C1 | `C1 preflight: out of GPU memory on the longest construction text` | `RSE_LCB_C1_GPUS_PER_REPLICA=2 bash scripts/rse/lcb_02_build.sh` (each C1 model on 2 cards: 3 replicas on GPUs 2-7, slower, same numbers) |
| 02 build | out of memory in training / C1 after the preflight passed, or a hang in the concurrent build | `RSE_LCB_BUILD_SERIAL=1` (T1 on its `RSE_LCB_T1_GPUS` cards, then C1 on all 8); report the log |
| 00 prepare, grading | Docker workers killed (OOM) / grading faults | do not change `RSE_LCB_GRADE_PROCS` after prepare (locked); report `grading_faults.jsonl`. A smaller pool needs a new run dir |

Never edit `run_lock.json`, `shards.json` or a `stage.json` to get past a refusal.

## 3. Resume

Rerun the same script with the same environment. Completed steps (`done/<step>.json`) and complete scoring stages
(`score_complete.json`) are verified and skipped; an interrupted scoring stage continues its job dirs (fw01.gen
resumes by item and seed block; the grade cache re-uses graded programs of the same grader identity). A killed
script leaves `$RSE_LCB_OUT/.i2_lock`: check that no `lcb_*.sh` process is alive, then remove it (`rm -r`; it holds one
`owner` file). A resume refuses when the run lock no longer matches: changed code digest, grader
identity (pool size, limits, image), tokenizer, split, or concurrency; a scoring stage also refuses another ordered
GPU list (`shards.json`) or cards of another size than the run lock's serving plan. If a card dies mid-stage, the
stage cannot continue on 7 cards: ask the user (a new run dir, or wait for the card). Do not "fix" any of that by
editing the run lock.

## 4. Never verified locally (check on the first server run)

1. vLLM serving of Qwen3.5-9B with LoRA slots at 80k on an 80 GB H800: context check (prompt + 81,920 + slack <=
   131,072), server launch at 0.95 GPU memory utilization, `max-num-seqs` 128, the real KV pool size (the plan
   assumes ~1.47M tokens; the 32 KiB / token figure assumes 4 KV heads), preemptions at concurrency 24 (the probe
   numbers in `health.md`).
2. Real token ids: `</think>` detection, answer-region decode, `keep_tokens` for L_S in the health stage (build
   refuses without them).
3. Docker sandbox: image build, `--network none`, read-only rootfs, pids / memory / tmpfs limits, process-group kill,
   `docker rm -f` under load, grading throughput (CPU-s per sample) at the pinned pool size, how many time-limit
   verdicts the isolated re-run changes (`timeout_reruns` in health.md).
4. The real T1 LoRA training and C1 activation passes on H800 (T1 split over GPUs 0-1 with `device_map
   "balanced"`, C1 on GPUs 2-7, the preflight peaks, ||dW|| > 0, guard pass of each candidate), and the build time
   (the ~2-2.5 h wall guess).
5. The matched random edits and the zero adapters served together with the candidates on one replica.
6. GPU-hour rates on H800: health trajectories per GPU-hour; the eval estimate derived from it (every number in
   the section 1 table).
7. The grading-defect audit of 30 W items (manual).
8. nvidia-smi based concurrency default on the actual card (expected 24 for 79.6 GiB); `os.sched_getaffinity` CPU
   count under the job's cpuset; the GPU preflight's parsing of the real nvidia-smi output (tested only against a
   fake nvidia-smi).
9. `fetch_lcb.sh` against the live mirror (sizes / hashes at the pinned revision).
10. flash-linear-attention (`fla`) is importable in the GPU venv, before step 02:
    `$RSI_PYTHON -c "import fla, fla.ops.gated_delta_rule, fla.modules"`. The T1 / C1 build runs Qwen3.5's linear
    attention through transformers, which uses these kernels when it can import them and otherwise falls back to a
    pure-torch chunked path that needs far more memory (T1 would not fit 2 cards) and is much slower. The selection
    happens inside transformers (not in this repo), so the build does not check it: do it by hand.

Laptop checks that were run: `python3 -I -m pytest -q lora_code/tests fw01/tests rse/tests -p no:warnings`,
`bash scripts/rse/lcb_mock_e2e.sh all`, `bash scripts/rse/lcb_mock_e2e.sh integration`, and the mock sequence
00 -> 04 (plain; with a rebalance; with a failing gate stopped at 01 and 02, then continued by the recorded override
and by the env override).

## 5. What changed versus the 7 x B300 plan

| item | 7 x B300 (~270 GB) | 8 x H800 (80 GB) | effect on results |
|---|---|---|---|
| `RSE_GPUS` default | `0,1,2,3,4,5,6` | `0,1,2,3,4,5,6,7` (`lcb_common.sh`, `rse/lcb/{cli,score,stage}.py`) | none: items are dealt to replicas by expected work, seeds are per (item, block) |
| requests per replica (health; eval unless re-set) | 64 (up to 128 sequences) | 24 (up to 48), chosen by prepare from nvidia-smi and locked | none (batching only); slower |
| prepare without a GPU memory reading | locked 64 silently | refused unless `RSE_LCB_CONCURRENCY` is given | none |
| scoring launch on another card size | not checked | refused (one card model per run dir) | none |
| T1 training | 1 GPU | 2 GPUs, model split evenly (`RSE_LCB_T1_GPUS`); preflight pass on the longest text | none: same model, texts, order, seeds, steps |
| C1 | 6 GPUs, one model each | 6 GPUs (2-7), one model each; preflight; fallback `RSE_LCB_C1_GPUS_PER_REPLICA=2` | none |
| GPU preflight in the scripts | none | every GPU step: cards listed, idle, no `CUDA_VISIBLE_DEVICES` remap | none |
| GPU-hour expectations | health 15-25, build ~7 | health ~35-75, build ~16-20, eval >= ~4.7 x health (all unmeasured) | none; a budget in B300 GPU-h needs re-stating |
| unchanged | seeds, sets (L_T / L_S / L_E), the 80k cap, sample counts 8 / 8 / 16, gate rules, `max-num-seqs` 128, max-model-len 131,072, every refusal and lock | | |
