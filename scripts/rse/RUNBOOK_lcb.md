# RUNBOOK: iter-2 v3 LiveCodeBench run on the GPU server (steps 00-04)

Plan: `research-plan/iter-2/plan-v3-livecodebench.md` (the block "修订 v3.1" overrides the rest). One cap, 80k =
81,920 tokens. Roles: L_T sealed (never read), L_S construction, L_E evaluation. This file is the operator sequence.
Design details: `scripts/rse/README_lcb_stage.md` (steps 02-04) and the module docstrings of `rse/lcb/*.py`.

## 0. Before the first command

The LCB code is uncommitted in the laptop worktree (branch `rse/iter2`). A fresh clone only works after these
files are committed and pushed (the user decides when): `rse/lcb/`, `rse/i2/`, `rse/data/sets_lcb.json`,
`rse/data/sealed/lcb_sealed_test_ids.json`, `rse/data/sets_i2.json`, `data/scripts/{fetch_lcb.sh,normalize_lcb.py,
lcb_v6_sources.json}`, `scripts/rse/lcb_*.sh`, the modified `fw01/gen.py`, `eval/sandbox/inside_grade.py`,
`eval/grade_code.py`, and the tests.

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
| `RSE_GPUS` | `0,1,2,3,4,5,6` (default) | one vLLM replica per GPU |
| `RSE_LCB_OUT` | default `experiment_records/rse_lcb/qwen359b` | the run dir; keep it the same for every step |
| `RSE_LCB_RAW_DIR` | default `data/raw/livecodebench` | raw release_v6 files (~4.49 GB) |
| `RSE_LCB_ITEMS_DIR` | default `experiment_records/rse_lcb_items` | exported L_S / L_E item files |
| `RSE_LCB_SANDBOX` | `docker` (default) | grader backend; `local` only by explicit choice; `fake` is refused outside mock |
| `RSI_SANDBOX_IMAGE` | `rsi-eval-sandbox:0.1` (default) | the grader image |
| `RSE_LCB_GRADE_PROCS` | **pin it**, e.g. `24` | grading pool size is part of the grader identity in the run lock; unpinned, a resume on a node with another CPU count (or cpuset) fails the lock |
| `RSE_LCB_CONCURRENCY` | leave unset first time | requests per replica; default 64, lowered at prepare on a small card; then fixed by the run lock |
| `RSE_LCB_PROBE_S` | `30` (default) | vLLM /metrics sampling interval |
| `RSE_N_BOOT` | `2000` (default; the real gate refuses fewer) | bootstrap resamples |
| `RSE_I2_ITER1_RUN` | optional: iter-1 run dir | only for the descriptive F1 candidate |

Never set on the server: `RSE_MOCK`, `RSE_LCB_MOCK_*`, `RSE_LCB_FAKE_DEPS`, `RSE_I2_MOCK_*` (the scripts exit 3).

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
after each step, logs to `logs/<step>.log`, and charges GPU steps (wall time x all GPUs) to `gpu_hours.tsv`.
`RSE_DRY_RUN=1` runs every CPU check and stops (exit 0) before the first GPU step.

| step | dry run | real | GPU-h (estimate) |
|---|---|---|---|
| 00 prepare (CPU) | `RSE_DRY_RUN=1 bash scripts/rse/lcb_00_prepare.sh` | `bash scripts/rse/lcb_00_prepare.sh` | 0 |
| 01 guard + health | `RSE_DRY_RUN=1 bash scripts/rse/lcb_01_health.sh` | `bash scripts/rse/lcb_01_health.sh` | guard ~0.5; health 15-25 (plan; 2,328 trajectories at 80k, coding answers may be longer than math) |
| 02 hard-check, calibrate, (s-extra), build | `RSE_DRY_RUN=1 bash scripts/rse/lcb_02_build.sh` | `bash scripts/rse/lcb_02_build.sh` | build ~7 (1 h wall x 7 GPUs, not measured yet); s-extra 6-8 if needed |
| 03 hard-freeze + eval | `RSE_DRY_RUN=1 bash scripts/rse/lcb_03_eval.sh` | `bash scripts/rse/lcb_03_eval.sh` | about 11,000 trajectories at 8/8/16; the number printed before the server is the estimate to use |
| 04 gate (CPU) | — | `bash scripts/rse/lcb_04_gate.sh` | 0 |

**Which number is authoritative.** Before a GPU step: the `estimate` line the script prints (`stage.py estimate`,
from the health stage's measured tokens per GPU-hour; before the health stage there is only the plan's guess). After
a step: `gpu_hours.tsv` (wall x GPUs, including server start-up and grading tail) is the budget charge. The stage
ledgers (`<stage>/throughput.jsonl`, the `Cost` line of `analysis/health.md`) count generation only and are lower.

### Step 00: prepare (CPU)

Checks raw hashes (once; `RSE_LCB_REVERIFY=1` repeats), the normalisation, the split (`split --check`), exports or
syncs the item files (`export-items --sync`), runs the grader self-check on 20 problems in the Docker sandbox, then
writes the run lock (model fingerprint, tokenizer, grader identity incl. pool size and limits, image id, sets, tests
index, prompt format, concurrency for the detected card).

Check after:
- `analysis/grader_selfcheck.json`: `"all_agree": true`, `faults` 0, both `fault_checks` say `fault (ok)`,
  `hidden_tests_loaded` > 0.
- `logs/lcb_split_verify.json` ok; `run_lock.json` core has `lcb_grader_image_id` (not null), `lcb_concurrency`,
  `tokenizer_sha256`, and `lcb_split_prepare`.
- If the card has < ~100 GB, prepare lowers the concurrency (printed; `config.serving_plan`). If nvidia-smi failed,
  set `RSE_LCB_CONCURRENCY` explicitly and rerun prepare.

### Step 01: guard calibration + health (GPU)

Guard v3 calibration of this run, then the zero adapter on L_S u L_E (4 samples per item, seed blocks 0-1, 80k),
graded inline, vLLM /metrics sampled. Then `health-report` and `health-gate`.

Check after:
- `guard/guard_stability.json`: `stability_pass` true.
- `health/score_complete.json` exists; `analysis/health.md`: the gate table, the line `HEALTH GATE: PASS`,
  `Serving probe` (KV usage p95, preemptions), `EVAL CONCURRENCY` recommendation, grading faults 0, isolated
  time-limit re-runs (how many verdicts CPU contention changed).
- `health/gate.json`: `pass`, `W_share` (>= 15%), `T_share` (<= 5%), `n_hard` (>= 80).
- `analysis/health_w_audit.jsonl`: the 30 W items for the **manual** grading-defect audit (<= 10% defects). This
  audit is not automated; do it before step 02.
- Optional: if the probe recommends a different eval concurrency, apply it once before step 03:
  `$RSI_PYTHON -I rse/lcb/cli.py set-eval-concurrency --run-dir $RSE_LCB_OUT --value N --reason '...'`.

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
  (concurrent T1 || C1 or serial), `material.t1_skipped`, `material.health_gate`. `build/<cand>/build_record.json`
  per candidate. A T1 module with ||dW|| = 0 stops the build (`BuildInfraError`): fix, then rerun (finished
  candidates are kept). If the concurrent build misbehaves: `RSE_LCB_BUILD_SERIAL=1`.

### Step 03: hard-freeze + eval (GPU)

`RSE_DRY_RUN=1` prints the estimate and stops before hard-freeze (nothing written). The real run freezes the hard
set (`hard/frozen.json`), then evaluates T1, R-T1, C1, R-C1 and the two zero adapters zT, zC on it at 80k.
Check after: `eval/score_complete.json`, `eval/counts.json`, grading faults 0 in the ledger close entries,
`eval/metrics_probe.jsonl` (preemptions). If neither candidate was built, eval is a no-op and step 04 reports
`no_usable_candidate`.

### Step 04: gate (CPU)

`analysis/gate.json` and `analysis/report.md`: run verdict `pass` / `reject` / `reject_partial` / `unresolved` /
`no_usable_candidate`, per candidate the 97.5% bounds of L, dC vs the matched random, dT, the time-limit re-run
counts. A `pass` means: stop and ask the user before anything else.

## 2. Resume

Rerun the same script with the same environment. Completed steps (`done/<step>.json`) and complete scoring stages
(`score_complete.json`) are verified and skipped; an interrupted scoring stage continues its job dirs (fw01.gen
resumes by item and seed block; the grade cache re-uses graded programs of the same grader identity). A killed
script leaves `$RSE_LCB_OUT/.i2_lock`: check that no `lcb_*.sh` process is alive, then remove it (`rm -r`; it holds one
`owner` file). A resume refuses when the run lock no longer matches: changed code digest, grader
identity (pool size, limits, image), tokenizer, split, or concurrency. Do not "fix" that by editing the run lock.

## 3. Never verified locally (check on the first server run)

1. vLLM serving of Qwen3.5-9B with LoRA slots at 80k: context check (prompt + 81,920 + slack <= 131,072), server
   launch, `max-num-seqs`, KV pool size, preemptions at concurrency 64 (the probe numbers in `health.md`).
2. Real token ids: `</think>` detection, answer-region decode, `keep_tokens` for L_S in the health stage (build
   refuses without them).
3. Docker sandbox: image build, `--network none`, read-only rootfs, pids / memory / tmpfs limits, process-group kill,
   `docker rm -f` under load, grading throughput (CPU-s per sample) at the pinned pool size, how many time-limit
   verdicts the isolated re-run changes (`timeout_reruns` in health.md).
4. The real T1 LoRA training and C1 activation passes on GPU (the concurrent schedule, memory of two models on two
   GPUs, ||dW|| > 0, guard pass of each candidate), and the build time (the 7 GPU-h guess).
5. The matched random edits and the zero adapters served together with the candidates on one replica.
6. GPU-hour rates: health trajectories per GPU-hour; the eval estimate derived from it.
7. The grading-defect audit of 30 W items (manual).
8. nvidia-smi based concurrency default on the actual card; `os.sched_getaffinity` CPU count under the job's cpuset.
9. `fetch_lcb.sh` against the live mirror (sizes / hashes at the pinned revision).

Laptop checks that were run: `python3 -I -m pytest -q lora_code/tests fw01/tests rse/tests -p no:warnings`,
`bash scripts/rse/lcb_mock_e2e.sh all`, `bash scripts/rse/lcb_mock_e2e.sh integration`, and the mock sequence
00 -> 04 (plain; with a rebalance; with a failing gate stopped at 01 and 02, then continued by the recorded override
and by the env override).
