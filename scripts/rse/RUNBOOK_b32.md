# RUNBOOK: b32 = fixed 32k-token budget, two domains (code, math), generation 1

This is the operator sequence for one b32 run per domain on the GPU server. The design is in the module docstrings of
`rse/b32/*.py`; the frozen experiment specification is summarised in section 1.

**Hardware: 8 x H800 (80 GiB each, GPUs 0-7), one whole node.** Qwen3.5-9B bf16, one vLLM replica per GPU at 0.95
memory utilisation (measured: weights 18.42 GiB, KV pool 54.14 GiB = 1,747,106 tokens per replica).

Every GPU-hour figure below is an a-priori estimate until the health stage of that domain has run. After that, every
script prints `[b32] estimated cost of <what>: ...` from the measured health throughput before it starts a server.

## 1. What is measured

On Qwen3.5-9B the base model almost never finishes wrong; it fails by truncation (LiveCodeBench at the 81,920 cap:
C 76.5%, W 3.4%, T 20.1%). b32 therefore evaluates every generation stage at one cap of **32,768 generated tokens**.
A truncation is a failure, and a truncated -> correct conversion is a gain.

- Outcome per sample: **C** = finish `stop`, n_tok <= 32,768 and graded correct. **W** = finished and graded wrong.
  **T** = anything else.
- Domains and roles:

  | domain | S (construction) | E (evaluation) | grader |
  |---|---|---|---|
  | code | **T_S**, TACO-Verified, **600** problems (`rse/data/sets_taco.json`, `rse.taco`; built on the server by `scripts/rse/taco_00_prepare.sh`) | **L_E** of LiveCodeBench v6, **282** items (`rse/data/sets_lcb.json` unchanged) | the official LCB grading code (`rse.lcb.grade`, Docker sandbox) for both; T_S with the TACO tests index and tests dir (`rse.taco.items.make_grader`), L_E with the LCB tests index |
  | math | DAPO pool `rse/data/sets_v1.json`: E_a minus exclusions, **279** items | E_b minus exclusions, **285** items | strict math grader `rse.grading.strict_grade` |

  **LiveCodeBench v6 is reserved for evaluation (user decision).** The code construction role is T_S. L_S is **not used
  by generation 1 at all**: it is never scored and never built from, and stays a fresh evaluation set for later
  generations. L_T stays sealed (only its hash enters the run lock). An L_E or L_S id that reaches construction is
  refused by name (`rse.b32.domain.CodeDomain.check_construction_ids`).

  **Stated limitation (code).** T_S is almost entirely stdin problems (AtCoder / Codeforces; the selection keeps very
  few CodeWars / LeetCode problems), while L_E is about 42-46% functional (LeetCode, call-based; the health report
  prints the exact share of both roles: `testtype_mix` in `analysis/health.json`). The candidates are built on a
  different problem-format mix than the one they are evaluated on, so any effect on the functional part of L_E is a
  transfer result. `analysis/health.md` prints this limitation with the measured shares.

  The sealed math test list is never used. Hc_pool is not used. The math exclusions are the items already
  known to have defective gold answers (F5): `h_dev_v1.json` "excluded" plus the reviewed items with an exclude
  judgement (`rse/i2/exclusions.py`). That is 36 ids today (21 in E_a, 15 in E_b), excluded from both roles.
- Health / selection stage: zero adapter, 4 samples per item (seed blocks 0-1, n = 2 per block), fresh at 32k, on S u E.
  Code has two scoring stages because one LCB grader mounts one tests dir: `<run>/health` (L_E, LCB tests index; the
  selection stage of H / V) and then `<run>/health_s` (T_S, TACO tests index; the construction material). Same seeds,
  cap and adapter; each stage keeps its own frozen shards, completeness record and grading-fault log; the health gate
  hashes both stage specs (a rerun of either makes the gate stale) and sums their unresolved faults; the frozen
  headroom record fixes the fingerprints of both stages, so neither the selection samples nor the T_S construction
  material can be redrawn after the freeze (every later step refuses it). Each stage must be of its role and item
  source (`health`: L_E, dataset `lcb_v6`; `health_s`: T_S, dataset `taco_verified`). Math has one stage.
- Headroom set **H** = the E items with at least one non-C sample among their 4 selection samples. Solved set
  **V** = E minus H. Both are frozen (ids + hash) at the end of `b32_01`, before any build or evaluation server (F8).
- Candidates, built from the domain's S samples only, each with a matched random of the same per-module norm:
  - **T1**: self-distillation LoRA, rank 16, trained on one finished-correct S sample per item.
  - **C1**: within-item contrastive direction on `mlp.down_proj` (layers 10-21). Positives are C samples, negatives are
    W **and T** samples of the same item, on a thinking-prefix region (F1, section 6).
- Evaluation on H at 32k: zero references zT and zC (8 samples each, pooled into a 16-sample reference). T1 / R-T1 use
  zT's seed blocks, C1 / R-C1 use zC's (8 samples each). Comparison blocks start at 2 (no selection block is reused).
- Solved-item guard on V: every built candidate, its random and a zero adapter zV, 8 samples per item (F2).
- Gate per domain, two candidates (Bonferroni: one-sided 97.5% by-item bootstrap bounds, 2,000 resamples):
  - **pass** = lower(dC_H) > 0 AND lower(dC_H(candidate) - dC_H(matched random)) > 0 AND the solved-item guard
    lower(dC_V, one-sided 95%) > -3 points (vacuous when V is empty; a candidate usable on H but rejected by the
    degeneracy guard at the solved stage fails this criterion instead of being read as the zero edit on V);
  - **reject** = upper(dC_H) < +5 points;
  - otherwise **unresolved**. Pass is checked first.
  - Reported without a gate role: dW, dT, the split of dC into T->C and W->C mass, mean tokens of finished samples.
- Optional follow-up (passing candidates only): H at a 65,536 cap, 4 samples for the candidate and a zero adapter.

Only generation 1 is implemented. A later generation uses a new run dir whose lock names a base adapter; prepare refuses
any generation other than 1.

## 2. Environment variables

Set these in the shell or tmux window that runs every step.

| variable | value | meaning |
|---|---|---|
| `RSE_B32_DOMAIN` | `code` or `math` (**required**) | the domain of this run dir; every script exits 3 without it |
| `RSE_TACO_RAW_DIR` / `RSE_TACO_PROCESSED_DIR` / `RSE_TACO_TESTS_DIR` / `RSE_TACO_ITEMS_DIR` | leave unset | TACO locations (`rse/taco/config.py`; defaults `data/raw/taco_verified`, `data/processed/taco`, `data/processed/taco/taco_tests`, `experiment_records/rse_taco_items`); must be the same for `taco_00_prepare.sh` and every code b32 step |
| `RSE_TACO_ROUNDS` | unset (default 3) | reference-check rounds of `taco_00_prepare.sh` |
| `RSE_B32_OUT` | default `experiment_records/rse_b32/<domain>/qwen35-9b` | the run dir; keep it the same for every step of a domain |
| `RSI_PYTHON` | `~/venvs/rsi-gpu/bin/python` (default) | the GPU venv |
| `RSE_MODEL` | `qwen3.5-9b` (default) | model key; checkpoint and tokenizer resolved by `rse/cli.py resolve-model` |
| `RSE_GPUS` | `0,1,2,3,4,5,6,7` (default) | physical nvidia-smi indices, one replica per GPU; keep the same ordered list for the whole run |
| `CUDA_VISIBLE_DEVICES` | **unset** | the replicas set it themselves; a remapping list makes the GPU preflight exit 3 |
| `RSE_LCB_GRADE_PROCS` | **pin it** for code, e.g. `24` | LCB grading pool size, part of the grader identity in the run lock; math runs neither warn about it nor verify the LCB split |
| `RSE_LCB_SANDBOX` | `docker` (default) | LCB grader backend (code) |
| `RSE_B32_CONCURRENCY` | **leave unset** | requests per replica at 32k; default = the plan of section 5 (code 36, math 40); required on another card size; recorded at prepare |
| `RSE_B32_CONCURRENCY_64K` | leave unset | requests per replica at 64k (follow-up; default 16) |
| `RSE_B32_S_EXTRA` | `1` only after build exit 7 | `b32_02` first runs s-extra (4 more zero-adapter samples per S item) |
| `RSE_B32_T1_GPUS` | unset (default 1) | GPUs the T1 training model is split across; `2` is the fallback when the T1 preflight runs out of memory |
| `RSE_LCB_C1_GPUS_PER_REPLICA` | unset (default 1) | fallback when the C1 preflight runs out of memory: each C1 replica split over 2 GPUs |
| `RSE_LCB_BUILD_SERIAL` | unset | `1`: T1 then C1 (no concurrent build), the fallback switch |
| `RSE_B32_COUNTS` | unset (default `{"cand_samples": 8, "random_samples": 8, "ref_samples": 16, "guard_samples": 8}`) | JSON override of the evaluation sample counts; recorded in the run lock before the first evaluation trajectory |
| `RSE_B32_GUARD_SAMPLES` | unset (default 8) | samples per V item in the solved-item guard (even, >= 2; `2` = the frozen spec's value, see F2) |
| `RSE_B32_CALIBRATE` | unset | `0`: `b32_04` skips the CPU calibration |
| `RSE_B32_CALIBRATE_REPS` | unset (default 2000) | calibration replicates |
| `RSE_N_BOOT` | `2000` (default) | bootstrap resamples; the real gate refuses fewer |
| `RSE_DRY_RUN` | `1` to see estimates | every script prints its estimate and stops before the first GPU step |
| `PYTORCH_CUDA_ALLOC_CONF` | unset | `b32_02` sets `expandable_segments:True` for the build step unless set |

Never set on the server (the scripts exit 3): `RSE_MOCK`, `RSE_B32_MOCK_*`, `RSE_LCB_MOCK_*`, `RSE_I2_MOCK_*`.

Laptop only (`RSE_MOCK=1`): `RSE_B32_MOCK_TACO_MANIFEST` (a synthetic T_S manifest, `write_mock_taco_manifest`;
a manifest marked mock is refused outside `RSE_MOCK=1` even at the real location), `RSE_B32_MOCK_MIN_H` (overrides
the minimum |H|, gate-failure test),
`RSE_I2_MOCK_SKILL` (stage labels `eval` / `solved` / `followup`), `RSE_LCB_MOCK_BUILD_FAIL=T1,C1`.

Every new terminal:

```bash
export RSE_MODEL=qwen3.5-9b RSE_GPUS=0,1,2,3,4,5,6,7 RSE_LCB_GRADE_PROCS=24
unset CUDA_VISIBLE_DEVICES RSE_B32_CONCURRENCY RSE_B32_CONCURRENCY_64K
export RSE_B32_DOMAIN=code        # or math; one run dir per domain
```

## 3. Operator sequence (per domain)

Run the whole sequence for `RSE_B32_DOMAIN=code`, then for `RSE_B32_DOMAIN=math` (or the other order). The two run
dirs are independent.

### 3.0 Code only, once, before `b32_00`: the TACO construction set T_S

CPU plus Docker (the reference check runs every selected problem's TACO reference solutions in the LCB sandbox). Needs
`data/processed/lcb_v6.jsonl` matching `rse/data/sets_lcb.json` (all LCB rows enter the leak check as in-memory
hashes only), the Docker image `rsi-eval-sandbox:0.1`, about 1.93 GB of disk for the raw file plus about 1.3-2 GB for
the derived tests file. With `--check` reruns, point `TMPDIR` at a disk with about 2 GB free.

```bash
RSE_DRY_RUN=1 bash scripts/rse/taco_00_prepare.sh                    # checks only, nothing downloaded or written
RSE_LCB_GRADE_PROCS=<ncpu> bash scripts/rse/taco_00_prepare.sh       # download (resumable, sha256-pinned), normalise,
                                                                     # leak check, candidates, up to 3 Docker reference-
                                                                     # check rounds + select --write, select --verify,
                                                                     # export-items --sync, stats; ends "[taco] T_S ready"
```

Exit 3 from `taco_00_prepare.sh` = the selection still needs reference checks: rerun it (or `RSE_TACO_ROUNDS=N`).
Check `python3 -I rse/taco/cli.py stats`: 600 ids, the platform x difficulty table, `counts.testtype` (expected
almost all stdin), the shortfall (should be empty).

**Commit afterwards** (on the server branch, then pull on the laptop): `rse/data/sets_taco.json` and
`rse/data/taco_refcheck.json`. Do not commit the raw file, `data/processed/taco/*` or
`experiment_records/rse_taco_items/*` (derived; their hashes are in the manifest and the run lock, and
`taco_00_prepare.sh` re-derives / verifies them). The code b32 run dir must be prepared from the commit that contains
these two files, because the run lock records their hashes.

### 3.1 Per domain Only one script may run per run dir at a time (lock `$OUT/.i2_lock`, exit 6), and the two domains
must not share GPUs at the same time. Before each GPU script, run it once with `RSE_DRY_RUN=1` to read the estimate.

```bash
bash scripts/rse/b32_00_prepare.sh      # CPU: item checks (code: T_S manifest + item file required, exit 4 without
                                        #   them -> run scripts/rse/taco_00_prepare.sh first), (code) LCB grader
                                        #   self-check, concurrency plan, run lock
bash scripts/rse/b32_01_health.sh       # GPU: guard calibration, health stage(s) (code: health = L_E, then
                                        #   health_s = T_S), report, health gate, H / V freeze
bash scripts/rse/b32_02_build.sh        # GPU: T1 / C1 + matched randoms (exit 7 -> rerun with RSE_B32_S_EXTRA=1)
bash scripts/rse/b32_03_eval.sh         # GPU: H stage (eval), then the solved-item guard on V (solved)
bash scripts/rse/b32_04_gate.sh         # CPU: calibration, gate, analysis/gate.json + analysis/report.md
bash scripts/rse/b32_05_followup.sh     # optional GPU: 64k follow-up of the passing candidates only
```

What to check after each step:

1. `b32_00_prepare.sh`: the printed concurrency is code 36 / math 40 at 32k and 16 at 64k (`plan`). The run lock line
   gives S / E counts: code 600 / 282 (T_S / L_E), math 279 / 285. Code: the run lock core holds `taco` (T_S hash and
   count, the manifest file hash, the tests index hash and file hash, the normalised-file hash, the TACO config
   digest, the prompt version, the T_S item-file hash, and `leak_check_lcb_normalised_sha256`: the LCB file the T_S
   leak check used, which must be the one `rse/data/sets_lcb.json` was made from, else refused), `lcb_split_sha256`
   with L_E only, `lcb_unused_roles` `["L_S", "L_T"]` and the sealed L_T hash. A real code prepare also re-derives
   the T_S selection (`rse.taco.sets.verify(rederive=True)`: leak check against every LCB v6 row, refcheck record,
   tests lines; CPU, no code executed), as it re-derives the LCB split; any difference is refused. Every later step
   refuses a changed T_S manifest, tests index file or item file. A real prepare refuses a card that is not within 2 GiB of 79.6 GiB unless
   `RSE_B32_CONCURRENCY` is set.
2. `b32_01_health.sh`: read `analysis/health.md` (C / W / T overall, by role; code: role x difficulty, role x test
   type, T_S by platform / TACO difficulty / test type, the stdin vs functional mix of T_S next to L_E's and the
   stated limitation; token percentiles; grading faults per stage; |H| and |V|). **Exit 5 = the health gate failed** (|H| < 80, or unresolved grading
   faults). Stop and ask the user. Only on the user's explicit decision:
   `${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py health-gate-override --domain $RSE_B32_DOMAIN --run-dir $OUT --accept H[,faults] --reason "..."`,
   then rerun `b32_01`. The override is valid only for this health stage and these set hashes.
3. `b32_02_build.sh`: `[b32] build state: candidates` (or `no_usable_candidate`). **Exit 7 = fewer than 20 mixed S
   items**: nothing was built and the run lock is unchanged. Rerun with `RSE_B32_S_EXTRA=1 bash scripts/rse/b32_02_build.sh`.
   If the mixed count is still below 20 after s-extra, C1 is a recorded construction failure and T1 is still built.
   An out-of-memory stop in a preflight names its fallback (`RSE_B32_T1_GPUS=2` / `RSE_LCB_C1_GPUS_PER_REPLICA=2`).
4. `b32_03_eval.sh`: a no-op (exit 0, no server) when no candidate was built. Exit 2 = a scoring stage ended with
   errors or is incomplete; rerun to resume.
5. `b32_04_gate.sh`: prints the verdicts and the head of `analysis/report.md` (section 9).
6. `b32_05_followup.sh`: only when the gate passed a candidate (otherwise exit 0 with a message).

Every step is resumable: a complete scoring stage (`score_complete.json`) is verified and skipped; an interrupted one
continues its job dirs. `build` keeps finished candidates (their records re-checked against the material) and returns
a verified `candidates.json`.

### Exit codes

| code | meaning |
|---|---|
| 0 | ok |
| 1 | refusal or failure (a SystemExit with a message, e.g. a run-lock mismatch, an id outside S in `--ids-file`) |
| 2 | a scoring stage ended with errors or is incomplete (health, s-extra, eval, solved, followup): rerun to resume |
| 3 | environment / preflight refusal (domain unset, GPUs busy, a mock switch on a real run) |
| 4 | a required earlier step is missing (`require_done`) |
| 5 | health gate failed without a valid recorded override |
| 6 | run dir busy (`$OUT/.i2_lock`; a stale one from a killed run: check no b32 script is alive, then remove it) |
| 7 | fewer than 20 mixed S items and no s_extra (`build`): rerun `b32_02` with `RSE_B32_S_EXTRA=1` |

### Done names (`$OUT/done/<name>.json`)

prepare, guard, health, health_report, health_gate, headroom_freeze, s_extra, build, eval, solved, calibrate, gate,
followup, followup_report.

`b32_02` requires `health_gate` and `headroom_freeze`; `b32_03` requires `build`; `b32_04` requires `eval`; `b32_05`
requires `gate`.

### Commands by hand

`${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py <cmd> --domain code|math --run-dir R [--gpus 0,..,7] [--mock]` (`--domain` defaults to
`$RSE_B32_DOMAIN`). Commands: plan, check-items, prepare, guard, health, health-report, health-gate,
health-gate-override, headroom-freeze, health-state, estimate-health; s-extra (`--samples`), build (`--ids-file`),
build-state, estimate-build, estimate-s-extra; eval, solved, followup (`--candidates`), estimate-eval,
estimate-solved, estimate-followup; gate (`--n-boot`), report, followup-report, gate-state; calibrate (`--reps`,
`--prior`). The scripts already hold the run-dir lock: run commands by hand only when no script is running.

## 4. Expected sizes and costs

Trajectories per domain (H and V sizes are known only after `b32_01`; |H| + |V| = |E|):

| step | items | samples per item | code | math |
|---|---|---|---|---|
| guard calibration | own set | | about 1-1.5 GPU-h | about 1-1.5 GPU-h (F7: each run dir runs its own) |
| health | S u E | 4 | 882 x 4 = 3,528 (health: L_E 282 x 4 = 1,128; health_s: T_S 600 x 4 = 2,400) | 564 x 4 = 2,256 |
| s-extra (only after exit 7) | S | 4 | 600 x 4 = 2,400 (T_S) | 1,116 |
| build | S | | about 8-12 GPU-h (unmeasured) | same |
| eval | H | 4 x 8 + 16 = 48 | 48 x |H| | 48 x |H| |
| solved guard | V | 5 x 8 = 40 (T1, R-T1, C1, R-C1, zV) | 40 x |V| | 40 x |V| |
| follow-up (optional) | H | 4 per passing candidate + 4 (zF) | 8 x |H| per candidate | same |

A-priori GPU-hours (prior rate 2,500 generated tokens / s per replica = 9.0 M tokens per GPU-h; prior mean 18,000
tokens per code sample and 14,000 per math sample): health code about 7.1 GPU-h (L_E about 2.3, T_S about 4.8;
about 0.9 h of wall time on 8 GPUs), math about 3.5 GPU-h; s-extra code about 4.8 GPU-h, math about 1.7. Evaluation at
|H| = 160 and 20,000 tokens per sample on average (H items are long; truncations count 32,768): 7,680 trajectories,
about 17 GPU-h; the solved guard at |V| = 120 and 8,000 tokens: 4,800 trajectories, about 4.3 GPU-h. The printed
estimates replace these numbers once the health stage has run.

Code total per run dir, a priori: guard 1-1.5 + health 7.1 + build 8-12 + eval about 13-17 + solved about 4-6 +
optional follow-up 3-4, i.e. about 36-48 GPU-h (plus 4.8 if s-extra is needed); math about 33-40 GPU-h. The TACO
preparation (`taco_00_prepare.sh`) uses no GPU (Docker reference check on CPU).

Calibration priors (from earlier samples read at 32k): math C 72.9%, W 4.0%, T 23.1%; 328 of 600 items are not
all-correct over 14 samples. Code (80k health, optimistic for T at 32k): C 76.5%, W 3.4%, T 20.1%.

## 5. Serving concurrency (section 11 of the spec; locked at prepare)

Per replica, measured KV pool P = 1,747,106 tokens; budget 0.9 P = 1,572,395 tokens.

All-truncate bound: every running sequence grows from 0 to the cap, so its time-averaged live context is
prompt + cap / 2 with SD cap / sqrt(12). The p99 demand at c requests (n = 2 sequences per request) is
R x mean + 2.33 x sqrt(R) x SD with R = min(2c, 128). Safe c = the largest c whose p99 demand fits in the budget.
The locked value is safe c rounded down to a multiple of 4.

| | cap | prompt | live mean | live SD | safe c | locked | demand / pool at locked c |
|---|---|---|---|---|---|---|---|
| code | 32,768 | 1,500 | 17,884 | 9,459 | 38 | **36** | 84.4% (R = 72) |
| math | 32,768 | 500 | 16,884 | 9,459 | 40 | **40** | 88.6% (R = 80) |
| code follow-up | 65,536 | 1,500 | 34,268 | 18,919 | 18 | **16** | 77.0% (R = 32) |
| math follow-up | 65,536 | 500 | 33,268 | 18,919 | 19 | **16** | 75.2% (R = 32) |

The bound depends on the mean prompt length and the cap, not on the number of items: the 882 code health items
(3,528 trajectories) change the GPU-hours (section 4), not the locked concurrency. The code prompt prior of 1,500
tokens is the LCB value; T_S uses the same LCB prompt with TACO statements, whose length on the server is not yet
measured. The locked 36 stays within the bound for a mean code prompt up to 2,500 tokens (safe c = 36); at a mean of
3,000-4,000 tokens safe c drops to 35-34, i.e. 32 after rounding. The scorer refuses any prompt that does not fit
`max_model_len` before a server starts (`context.max_prompt_tokens` in `health_s/score_meta.json`). If the
`health_s` efficiency block in `analysis/health.md` shows KV pressure (preemptions, KV use near 100%), stop and use a
new run dir prepared with `RSE_B32_CONCURRENCY=32`.

Example (math, 32k, c = 40, R = 80): 80 x 16,884 + 2.33 x sqrt(80) x 9,459 = 1,350,720 + 197,133 = 1,547,853 tokens
= 88.6% of P, within 0.9 P. At c = 41 (R = 82) the demand is 1,584,070 > 1,572,395.

Validation: the same bound at 80k with 24 requests gives 138% of the pool, while the measured KV p95 there was 91.6%
(max 99.97%). The bound is conservative. `rse.lcb.config.serving_plan`'s lognormal model under-predicted (about 74%
p99), which is why b32 does not use it (F3). There is no eval-concurrency override command: the values are locked at
prepare (`RSE_B32_CONCURRENCY` / `RSE_B32_CONCURRENCY_64K` at prepare only, recorded as source `env`).

## 6. Decisions against the frozen specification (F1-F13)

- **F1 C1 token region.** The lcb C1 used the answer region (tokens after `</think>`), which a sample truncated inside
  its thinking does not have. b32 uses a thinking-prefix region with a per-item common length:
  span(s) = te - 1 when `</think>` closed (te = one past it); n_tok - 1 when finished without `</think>`; n_tok when
  truncated without `</think>`. End margin C1_END_MARGIN = 512 tokens: a sample is usable when span >= 256 + 512.
  An item is mixed when it has >= 1 usable C and >= 1 usable non-C (W or T) sample. R_i = min(8192, the shortest
  usable span of the item - 512). The region is the first R_i generated tokens, so no sample contributes its last 512
  thinking tokens before `</think>` (or before the cut): a short C sample's wrap-up just before `</think>` is never
  contrasted with the early exploration of a 32k truncated sample (audit b32 #2). The encoded text is prompt + completion[:R_i] (the model is causal, so these are the full
  trajectory's activations). The amplitude check NLL stays on the answer region of C samples (64 S items outside the
  mixed set). Minimum 20 mixed items; fewer and no s_extra -> exit 7.
- **F2 Solved-item guard samples.** At the frozen 2 samples per V item, pC about 0.95 and |V| about 150, the one-sided
  95% bound is about dC_hat - 2.9 points, so "lower > -3" false-fails about half of the no-effect candidates. Default
  8 samples per item (blocks 2-5) for every candidate, random and zV; `RSE_B32_GUARD_SAMPLES=2` restores the frozen
  value. The calibration reports false-fail and catch rates at 2 / 4 / 8.
- **F3 Concurrency** by the all-truncate bound (section 5), locked at prepare; `rse/lcb/config.py` unchanged.
- **F4 "Grading faults = 0"** means zero unresolved grading-fault units in the health stage. Faults resolved by a
  retry, math parser exceptions and LCB time-limit re-runs are reported, not gate rules.
- **F5 Math exclusions** = `h_dev_v1.json` "excluded" plus reviewed exclude judgements: 36 ids, S = 279, E = 285.
  Rules R1-R3 are not re-applied to the new samples.
- **F6 Math scoring** goes through `rse.i2.score.run` (no KV probe, round-robin shards): result-neutral.
- **F7** Each domain run dir runs its own guard v3 calibration (about 1-1.5 GPU-h each).
- **F8** H and V are frozen at the end of `b32_01`, before any build or evaluation server.
- **F9 dC split.** Samples are unpaired, so "T->C mass" is reported as -dT and "W->C mass" as -dW (dC = -dT - dW).
- **F10** The old NI rule (dT upper bound), the L readout and `ni_margin_points` are not part of the b32 gate.
- **F11 Follow-up** is `b32_05_followup.sh`: fresh blocks [10, 11] shared by candidate and zF, cap 65,536,
  concurrency 16.
- **F12 T1 devices.** At 32k the longest training text is about 34k tokens: about 45 GiB (18 GB weights + 8.9 GB
  stored layer inputs + about 16 GiB recompute; the 10 GB loss chunk is not concurrent), so T1 trains on 1 GPU and C1
  uses the other 7 (one replica each). The T1 preflight is kept; `RSE_B32_T1_GPUS=2` is the fallback.
- **F13** The math health report has no difficulty breakdown (no metadata); code reports by role, role x difficulty
  (TACO labels medium / medium_hard / hard for T_S, LCB easy / medium / hard for L_E: the scales differ, so there is
  no pooled by-difficulty row), role x test type, and T_S by platform / TACO difficulty / test type.
- **F14 Code construction role = T_S (user decision).** LiveCodeBench v6 is evaluation-only: S = T_S (600
  TACO-Verified problems, leak-checked against every LCB v6 row, reference-checked in the LCB sandbox), E = L_E. L_S
  is unused in generation 1 (a fresh evaluation set for later generations); L_T sealed. The mixed-item minimum (20)
  and s-extra apply to T_S. T_S is almost all stdin while L_E is about 42-46% functional: stated limitation
  (section 1), printed in the health report with the measured shares.

## 7. Run dir layout

```
<run>/run_lock.json  guard/  health/ (stage; gate.json, gate_override.json)  headroom/frozen.json  s_extra/
<run>/health_s/      (code only: the T_S health stage, TACO tests index; its own grade log and fault log)
<run>/build/{T1,C1,R-T1,R-C1}/ + build/candidates.json (stage "b32-<domain>-build")
<run>/eval/ (H stage; counts.json; no_candidate.json)  solved/ (V stage)  followup/ (64k; plan.json)
<run>/calibration/{calibration.json,calibration.md}
<run>/analysis/{health.json,health.md,gate.json,report.md,followup.json,followup.md}
<run>/done/<step>.json  logs/  gpu_hours.tsv  .i2_lock
```

`build/C1/build_record.json` holds the mixed items with their R_i and negative outcome counts (`pairs[].R`,
`pairs[].neg_outcomes`), the check items and the amplitude search. `build/candidates.json` `material.c1_region` holds
R_i per mixed item (`R_by_item`), the distribution of R_i (`R_distribution`: n, min, p10, p25, median, p75, p90, max,
mean, at_region_max) and the mixed items lost to the 512-token end margin (`n_lost_to_end_margin`,
`lost_to_end_margin`, `n_mixed_without_margin`); `b32_02_build.sh` prints the same line before training. `build/T1/build_record.json` holds the picked
samples and the training-length summary. The run lock records `b32_build` (construction config digest, minimum 20)
when the build starts; later stages refuse a build made with another config.

## 8. If something goes wrong

- Code `b32_00` exit 4 "rse/data/sets_taco.json missing" or "the T_S item file is missing": run
  `scripts/rse/taco_00_prepare.sh` (section 3.0), commit the two manifests, rerun `b32_00`.
- Health gate exit 5: report |H| and the faults to the user; do not override on your own.
- Build exit 7: `RSE_B32_S_EXTRA=1 bash scripts/rse/b32_02_build.sh`.
- T1 preflight out of memory: `RSE_B32_T1_GPUS=2` (C1 then gets 6 GPUs), rerun `b32_02` (finished candidates kept).
- C1 preflight out of memory: `RSE_LCB_C1_GPUS_PER_REPLICA=2`, rerun.
- The concurrent build misbehaves: `RSE_LCB_BUILD_SERIAL=1`, rerun.
- A KV-cache preemption storm in vLLM: stop and report; the concurrency is locked, a change needs a new run dir.

## 9. Reading the results

`analysis/gate.json` (one per domain):

- `verdict`: `pass` (at least one evaluated candidate passes; `passed` lists them), `reject` (both evaluated and
  rejected), `reject_partial` (the evaluated one rejected, the other not built), `unresolved`, or
  `no_usable_candidate`. `next` says what to do.
- `candidates.<T1|C1>`:
  - `verdict` (`pass` / `reject` / `unresolved`, or `construction_failed` / `not_built` when it was never built: not
    a negative result for that construction).
  - `criteria`: `dC_lo_gt_0`, `vs_random_lo_gt_0`, `guard_lo_gt_minus3`, `dC_hi_lt_5` (which rule decided).
  - `readout_H`: dC, dW, dT on H with point, `lo`, `hi` (one-sided 97.5%), in points; `vs_random_dC` = candidate
    minus matched random.
  - `guard_V`: dC on V against zV at one-sided 95% (`guard_vacuous` when V is empty); `random_guard_V` is descriptive.
  - `flows`: `T_to_C` = -dT and `W_to_C` = -dW (net item-rate flows; F9).
  - `mean_tokens_finished` and `lengths` for candidate, reference and random ("shorter" versus "more correct").
- `counts` (the evaluation sample counts, equal to the run lock's), `reference.cwt` (C / W / T of the pooled zero
  reference on H at 32k).

`analysis/report.md` renders the same in English (a "MOCK RUN" banner on laptop runs). Read the per-candidate table
(dC, bounds, vs random, guard), then the flows: a pass driven by T->C mass means the edit makes the model finish
within 32k; W->C mass means it makes finished answers more correct. The optional `analysis/followup.md` labels each
passing candidate `better` (lower(dC at 64k) > 0), `faster` (passes at 32k, not better at 64k, fewer truncations at
32k) or `neither`; it is descriptive only.

`calibration/calibration.md` gives the smallest detectable dC_H at 80% power for |H| in 80 / 120 / 160 / 200, the
false-pass rate under a null and under a "random-equivalent" edit, and the guard false-fail / catch rates at 2 / 4 / 8
guard samples. An `unresolved` verdict is resolved only by more samples or items, decided with this file.

## 10. Laptop check (mock)

```bash
RSE_OUT_BASE=/tmp/b32mock bash scripts/rse/b32_mock_e2e.sh pass both   # b32_00 .. b32_05, both domains, mock
bash scripts/rse/b32_mock_e2e.sh all both                                # every scenario and refusal
python3 -m pytest rse/tests -q -k b32
```

The mock path uses the real manifests, ids and exclusion files (L_E, math), a synthetic mock T_S manifest for the code
construction role (`RSE_B32_MOCK_TACO_MANIFEST`, written by the e2e script into the output base: 600 ids, almost all
stdin, synthetic per-id metadata, no item file and no tests), fw01.gen mock generation, mock adapters and the real
lock / build / gate code. The code base run checks the two health stages (`health` lcb_v6, `health_s` taco_verified),
the T_S breakdown and the test-type mix with the stated limitation; the refusals include an L_E and an L_S id in
`--ids-file`. Delete the output base dir afterwards.
