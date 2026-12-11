# iter-1 run scripts (rse/, research-plan/iter-1/plan.md)

7 x B300 (GPUs 0-6). Model: `RSE_MODEL=qwen3.5-9b` (default) or `qwen3.8-27b`. Outputs: `$RSE_OUT`
(default `experiment_records/rse_iter1/<model>/`). Every stage is resumable (rerun the same script); every stage
runs on a laptop with `RSE_MOCK=1`.

Before the first stage
- Export the per-role item files ONCE (CPU only, before any GPU work): `python -I rse/cli.py export-items` (or
  `--items-dir D`; default `experiment_records/rse_items`, `RSE_ITEMS_DIR` selects another). It reads the shared pool
  `data/processed/simple_math_pool.jsonl` (regex id match: rows of other roles, the sealed test rows included, are
  never parsed) and writes, OUTSIDE `data/` (it refuses to write there; `data/processed` may be a shared checkout):
  `s_view/` (the S-only data view every session launch reads through `RSI_DATA_VIEW`: `processed/simple_math_pool.jsonl`
  with the S rows only, empty `simple_math_{eval,test}`, their split files), `heldout/{P,E_a,E_b}.jsonl` (scoring /
  notes only), `heldout/rse_canary.txt` (a random canary for the isolation probe) and `manifest.json` (hashes).
  Every later step only VERIFIES these hashes; the GPU preflight never scans the pool and never writes the items.
- Where held-out material must live on the server: the items dir (above all `heldout/`), `$RSE_OUT` (score dirs hold
  E_a / E_b / P answers) and `$RSE_REFERENCE_DIR` must lie under the repo checkout or under `$HOME`. The editor and
  replay sandboxes deny Python reads only under the repo root, `$HOME` and `/proc`; `/tmp`, `/scratch`, `/dev/shm`,
  `/data*` and other mounts ARE readable from inside a session. The real-run preflight refuses any of these paths
  outside the repo / `$HOME` (mock runs check the held-out items only). Do not keep copies of E_a / E_b / P files
  elsewhere on the machine (e.g. in /tmp) while sessions run: the sandbox cannot stop a read there.
- The model checkpoint must be the one iter-0 used (fingerprint 877343a9297ac7e2): the imported reference
  trajectories are refused otherwise.
- The iter-0 reference score dirs must be present: `$RSE_REFERENCE_DIR` (default
  `experiment_records/rse_iter0_hf/candidate_eval`) with `smoke_hist` (P), `ea_hist` (E_a), `eb_main` (E_b), each
  holding `gen/parent` (x8) and `gen/zero_r0..r6` (x2). The import checks model fingerprint, item ids and item hash,
  decoding, seed, block size, caps, samples per item, GDN prefill backend, grader version string, dataset and vLLM
  version (after the servers are up), and refuses on any mismatch. The grader string includes the versions of
  math-verify / latex2sympy2_extended / antlr4 / sympy: run with the same environment as iter-0.
- GDN prefill backend: `RSI_GDN_PREFILL_BACKEND` (default `triton`, the backend of the iter-0 final run); recorded in
  every job lock, score meta and in `gpu_hours.tsv`.

| # | command | what | GPU-h (plan §7, 0.00335 GPU-h / trajectory) |
|---|---|---|---|
| 0 | `bash scripts/rse/00_smoke.sh` | P set: 2 no-experience sessions (they also answer S at 64k, 500 x 4), guard v3 calibration (parent x8 on the 20 prompts, >= 12 stable prompts) and check-6 adapters (7 zero, 3 tiny random, 1 broken), P scoring with the imported iter-0 P reference + one fresh zero adapter, cards and notes (iter-1 rules), 2 raw-native + 2 attr sessions, P scoring, the nine checks | 4 (smoke) + 7 (S answers) |
| 1 | `bash scripts/rse/01_history_sessions.sh` | 8 no-experience sessions on S (64k material, construction notes <= 1,000 tokens) | part of "sessions etc. ~8" |
| 2 | `bash scripts/rse/02_score_ea.sh` | 8 candidates + 8 matched random (each on its own guard verdict) on E_a (300 x 2); iter-0 E_a reference imported (0 GPU-h); 1 fresh zero adapter (drift) | 32 + 2 |
| 3 | `bash scripts/rse/03_cards_notes.sh` | attribution cards (note: first 400 tokens + pointer; construction trace; layer set), ledger, M_0's notes (script-checked incl. the four iter-1 rules, <= 3 re-prompts) | < 1 |
| 4 | `bash scripts/rse/04_main_sessions.sh` | 12 raw-native + 12 attr sessions, one launch, interleaved per replica | part of "sessions etc. ~8" |
| 5 | `bash scripts/rse/05_score_eb.sh` | 36 candidates on E_b (300 x 2); iter-0 E_b reference imported; 1 fresh zero adapter (drift) | 72 + 2 |
| 6 | `bash scripts/rse/06_analyze.sh` | gate 0 (valid >= 8/12 per arm, A/A on E_a and E_b, drift on E_a and E_b), then D1 / D2 and the branch only if gate 0 passed; §5 diagnostics; `analysis/report.md` | 0 |
| | total | | ~127 (~146 with the 15% reserve) |

Plan §7 optional compression (not wired as a switch; it would need a config change agreed with the user): 10 per
main arm (saves ~12) and 4 history-pool random directions (saves ~8): ~107 (~123 with reserve). Unusable candidates
are not scored, so the real total is lower than the table.

Throughput: the smoke report measures GPU-h per trajectory from the per-pass throughput ledgers of the scoring stages
(`<score>/throughput.jsonl`: seconds and NEW trajectories recorded when the work was done; a rerun of a complete stage
adds nothing). More than 30% above 0.00335 stops the smoke stage and writes `smoke/report/throughput_stop.json`. There
is no stored or blanket approval: continuing needs a fresh confirmation that names THIS run's value and the hash of
that failed report, exactly as printed in the report: `RSE_CONFIRM_THROUGHPUT=<value>@<hash16> bash
scripts/rse/00_smoke.sh` (finished steps are skipped). Measured wall time x GPUs per stage is appended to
`$RSE_OUT/gpu_hours.tsv`.

Run integrity (iter-1 audit round 1)
- `00_smoke.sh` starts with `rse/cli.py preflight`: role files vs the manifest (hash check; the sealed list is never
  read), per-role item files and the S view (`$RSE_ITEMS_DIR`, exported once, hash check only), the three iter-0 reference dirs fully
  fingerprint-checked with this interpreter, then `$RSE_OUT/run_lock.json` (model fingerprint, mock flag, GDN backend,
  grader version, reference source hashes). The guard calibration and the vLLM runtime are added to it once; every
  later stage verifies the lock and refuses on any change.
- Every session launch is bound (`rse.binding.*`, from `rse/cli.py binding`) to the run lock and, as applicable, the
  guard calibration, the E_a reference and the published experience; gate 0 re-checks the main launch's binding.
- Each Paper B launch writes `gen_00/rse_allocation.json` (threads, arms, seeds, random partners); collection and
  gate 0 count every allocated attempt (no terminal state = refused at collection).
- Scoring writes `score_complete.json` only when every job of the full list is complete; cards (`stage-gate`: A/A
  and drift) and analysis refuse incomplete dirs. Replicas are frozen in `replicas.json` on the first pass.
- Cards / notes / experience are published atomically (`experience_complete.json` + `eb_blind_audit.json`); a dir
  without a valid record is moved to `<cards>.rejected-<time>` and never adopted.

Run integrity (iter-1 audit round 2)
- Model / tokenizer (B1): `common.sh` resolves the checkpoint through the CLI's own model resolution
  (`rse/cli.py resolve-model`, `eval/` on its path; `MODELS_DIR` as in rsicore) and exports `RSE_TOKENIZER` and its
  fingerprint `RSE_TOKENIZER_SHA`; a user-given `RSE_TOKENIZER` with another fingerprint is refused. The fingerprint is
  in the run lock core; every `binding` (each stage) refuses another one. `RSE_DRY_RUN=1` runs every CPU statement of
  a stage (real or mock) and stops (exit 0) right before its first GPU / model-weight step (rse/tests/test_audit_r2.py
  runs the REAL branch of 00 this way against a tiny fake checkpoint).
- S view (B2): session launches set `RSI_DATA_VIEW=$RSE_ITEMS_DIR/s_view`; evallib, lora_code.common and
  rsicore.draws then read processed items and split files from the view (S baseline, training examples, screen); the
  session entry refuses a launch without the view, with a view whose files differ from the export, or with a screen
  ids file that is not the S role. Paper B / FW-01 launches never set the variable: their data paths are unchanged.
- Isolation (B3): what the sandbox enforces -- a separate `python -I` child, cleared environment, rlimits, a Python
  audit hook (writes only in the workdir; reads under repo / `$HOME` / `/proc` refused; subprocess, exec, sockets
  refused) and, on Linux, `unshare -rn` (no network interface but a down `lo`; macOS: sandbox-exec deny network). What
  it does NOT enforce: there is no OS-level file allow-list (no mount namespace / Landlock); native code (ctypes,
  torch / safetensors I/O) bypasses the audit hook; paths outside repo / `$HOME` are readable. Every rse launch runs
  the isolation probe through each arm's real `run_python` tool (`gen_00/rse_isolation_check.json`; a failure stops
  the launch): reading / opening the canary next to the held-out files, listing that directory, opening a TCP
  connection and resolving a name must all be refused, and on Linux the child must see no interface but `lo`. The
  smoke check repeats it in the trace-replay sandbox. The native (ctypes) read is reported, never a pass condition.
- Grading (B4): every grading fault is logged with its unit (job, item, sample block or BF sample + cap, natural / BF
  phase) in `<score>/grading_faults.jsonl`; a later complete grading of the same unit appends a `resolved` line (the
  history is kept); completion requires no unresolved unit. A math-verify parser exception is not a fault: it counts
  as a wrong answer (the reference grader's semantics) and is logged in `grading_parser_exceptions.jsonl`.
- Guard step (B5): calibration, run-lock binding and the stability check are three completion states
  (`rse/cli.py guard-state`); a rerun of `guard-calibrate` does only what is missing; a FAILED stability check stands
  and stops at once (exit 1, nothing recomputed); move the guard dir aside (new `RSE_OUT`) to start over.
- Chain (B6): run lock -> guard calibration -> E_a completion record -> E_a stage gate -> reference manifest ->
  publication -> the arms' input digests, verified against current files by stages 03 / 04 / 05 (`verify-chain`), at
  the session entry of the main launch (the texts and directories it reads) and by gate 0 (also: E_a and E_b of the
  same run and calibration). An existing publication of another E_a completion record or gate is refused.
- Throughput and authorization (B7): every scoring pass opens an attempt in `throughput.jsonl` before export /
  servers and settles it at the end; an attempt left open by a hard kill is settled by the next pass (estimated). An
  open attempt or a missing ledger makes the smoke measurement unusable. Stages 1-5 run `rse/cli.py authorize`: the
  smoke permission must be of this run (lock core), this mode (a mock report never authorizes a real stage), both P
  completion records and the measurement digest unchanged.
- Arm x GPU balance (B8): both editor arms take the same pre-registered replica order and remainder quota (unit k of
  each arm -> replica k mod 7), random-attr stays on its attr source's replica; `replicas.json` freezes the order and
  the GPU UUIDs, `deployed_adapters.json` the deployed adapter digests; a resume on another GPU order is refused. The
  analysis reports allocated vs scored per arm per replica and a D2 sensitivity readout on replicas where both arms
  have scored candidates (descriptive; the §6 decision rule is unchanged).

Efficiency (iter-1, approved as "cannot alter any measured number"; requests, seeds, decoding, caps, placement,
batching, guard and records unchanged)
- One fixed `--max-loras` (`rse.score.MAX_LORAS = 9`: E_b's up to 6 candidates per replica + the 2 guard controls +
  an optional fresh zero adapter) for every scoring and guard-calibration server, so later starts can hit vLLM's
  torch.compile cache (iter-0 logs: cold start 7.2-8.5 min, warm 3.5 min). The cache-hit benefit is INFERRED from the
  iter-0 cache-directory names and timings: confirm it on the server (`~/.cache/vllm/torch_compile_cache`, and
  launch-to-ready times in `<score>/servers/*.log`). `--max-loras` is not part of the runtime identity, so job locks,
  the run lock and the reference import are unaffected. A stage whose allocation would need more slots on a replica
  refuses before any server starts.
- Scoring: the CPU adapter export runs while the servers start; adapters load on all replicas in parallel (per server
  in the same fixed order as before); a finished job does not re-read its token files at start-up.
- The throughput check's report carries `generation_only_descriptive` (GPU-h of the generation phase alone and busy
  replica-hours, per new trajectory; from the ledgers' additive `descriptive` field). It is NOT used by the stop rule:
  it is there so the user can judge a throughput stop.

Environment variables
- `RSE_REFERENCE_DIR`: the iter-0 reference score dirs (see above).
- `RSE_ITEMS_DIR`: the exported item files (see above).
- `RSE_REF_VERSION_P` / `RSE_REF_VERSION_E_a` / `RSE_REF_VERSION_E_b=<tag>`: re-run (fresh) the reference of that role
  in a NEW versioned score dir `<dir>@ref-<tag>` (the old dir is kept); the version list in the run lock is
  append-only, every later stage must name the current version. `RSE_FRESH_P_REFERENCE=1` = `RSE_REF_VERSION_P=fresh1`
  (~1,100 extra trajectories per smoke scoring, above the plan's smoke estimate).
- `RSE_DRY_RUN=1`: stop before the first GPU / model-weight step (above).
- `RSE_CONFIRM_THROUGHPUT=<value>@<hash16>`: per-run throughput confirmation (above).
- `RSE_TOKENIZER`: checkpoint dir for note token counts (real runs: resolved from `RSE_MODEL` by `common.sh`; a dir
  whose tokenizer files differ from the checkpoint's is refused; mock: a conservative byte-based estimate).
- `RSE_NO_PROGRESS_S` / `RSE_STAGE_DEADLINE_S`: scoring watchdog (default 2 h without progress on a replica / 48 h
  per stage); grading runs in a hard-timeout subprocess (faults recorded in `<score>/grading_faults.jsonl`).
- `RSI_GDN_PREFILL_BACKEND`: GDN prefill backend (default `triton`).
- Trace replay: the recovered exploration code is replayed only inside `rsicore.sandbox` (network-isolated child,
  cleared environment, rlimits); without a sandbox the slice-vs-artifact leg is "unverifiable", never run in-process.
- Mock only: `RSE_MOCK=1`; `RSE_MOCK_GUARD_REJECT=<regex>` forces guard rejections of matching candidate names;
  `RSE_MOCK_DRIFT_SKILL=<float>` shifts the fresh zero adapter (drift-stop test); every `RSE_SKIP_*` switch is refused
  unless `RSE_MOCK=1`.

Laptop test of all stages: `bash scripts/rse/mock_e2e.sh [healthy|gate-fail|both|negatives|all]` (`RSE_OUT_BASE` =
output root; synthetic iter-0-like reference dirs are generated and imported through the same fingerprint check).
`healthy` must pass gate 0 and report a branch; `gate-fail` makes every attr / random-attr candidate degenerate and the
report must say gate 0 failed with no D1 / D2 or branch. `negatives` (on copies of the healthy run): resume keeps
replicas and the throughput ledger; a missing allocated candidate or an incomplete sample set blocks analysis; a
changed guard calibration is refused; an E_a drift failure stops before cards; a partial experience is set aside and
never adopted. Mock numbers are synthetic and the report says so. `mock_e2e.sh` exports the items once to
`experiment_records/.rse_mock_items` (under the repo, so the isolation probe's canary is in a denied location).

Unit tests: `python3 -I -m pytest -q rse/tests`. Trace regression over the full iter-0 sessions (29 / 30 load_edit
programs recovered; the 30th governs its save inside a compound statement and is now refused as unverifiable):
`RSE_ITER0_DATA=experiment_records/rse_iter0_hf/candidate_generation python3 -I -m pytest -q rse/tests -k iter0_full`.

Notes
- Stages 1-6 refuse to start unless the smoke report permits execution (`RSE_SKIP_SMOKE_CHECK=1` overrides in mock
  mode only) and the guard calibration verifies against the run lock. All scoring stages use the same calibration.
- If a drift check fails ("reference must be re-run"), gate 0 fails; regenerate that set's reference with
  `RSE_REF_VERSION_<role>=<tag>` (a new versioned score dir) and rerun the stage that scores it and every later one.
- `collect` runs once per score dir (`RSE_RECOLLECT=1` forces); `03` keeps a complete, verified publication and never
  rebuilds it (the experience the main arms read must stay fixed).
- The sealed test ids are never read: the access-isolation probe uses synthetic forbidden ids and checks that the
  manifest's sealed hashes are all in the guard.

# iter-2 stage 1 (rse/i2/, research-plan/iter-2/plan.md §3)

Positive controls on the hard set: three scripted candidates (T1 self-distillation LoRA on M_0's own correct S answers,
C1 within-item contrastive direction, F1 = iter-1's H_t03) and their matched randoms, screened on H_dev at 64k, one
finalist confirmed on a fresh H_conf at 120k (122,880 tokens), gate G1 (pass / reject / unresolved). Decoding, seed
blocks of n = 2, guard v3 rule and the edit caps are iter-1's. Every adapter is loaded on every replica and the ITEMS
are spread over the 7 replicas (shard = round robin in the order of sha256('i2shard|' + id)), so each candidate and
its contemporaneous zero adapters are compared within replica. The zero adapters of a stage are one served LoRA
(--max-loras 9, the guard's value).

Seeds (rse/i2/config.py, checked before any server starts): a hard set's selection samples used seed block 0 (H_dev:
iter-0 zero_r0..r6; H_conf: `zsel`), so every comparison stage starts at block 1 and no comparison sample re-draws a
selection sample (the gate also refuses any (item, sample seed) overlap, recorded in `hconf/frozen.json`); the zero
adapters of a stage use disjoint blocks (screen z0..z3: blocks 1-2, 3-4, 5-6, 7-8; confirm c0 / c1: 1-4, 5-8); a
candidate and its matched random use z0's / c0's blocks (common random numbers: paired within item). No BF
continuation and no original-scorer grades of cut answers are generated (no iter-2 readout uses them); the 16k / 32k /
64k readouts are strict prefixes (finish 'stop' and n_tok <= cap).

| script | what | GPU-h (estimate) |
|---|---|---|
| `i2_00_prepare.sh` | Hc_pool item file (once, CPU), run lock, guard v3 calibration + stability | ~1 |
| `i2_01_screen.sh` | build T1 / C1 / F1 + R-T1 / R-C1 / R-F1 (T1 on GPU 0 while C1 shards over the other GPUs; the build is charged all GPUs), H_dev 69 items (`rse/i2/data/h_dev_v1.json`) x (6 adapters x 4 + 4 zero x 4) at 64k = 2,760 trajectories, loose rule -> `finalist.json` or terminal 'no finalist' | ~3 (up to ~7 charged) + ~19 |
| `i2_02_hconf.sh` | needs the verified `finalist.json`; Hc_pool 1,200 x base x 2 at 64k = 2,400 trajectories; hard = >= 1 W; exclusions by rule (+ `RSE_I2_HCONF_REVIEW`), frozen. Clean no-op (exit 0, no server) after 'no finalist' | ~11 (0 after 'no finalist') |
| `i2_03_confirm.sh` | (no-op after 'no finalist') H_conf (~113 items) x (ref 16 + finalist 8 + random 8) at 120k ~ 3,600 trajectories (24 / 12 / 12 if the step-0 recommendation is approved: ~5,400, ~49 GPU-h) | ~33 |
| `i2_04_gate.sh` | G1, the 64k-only flag, `analysis/gate.json`, `analysis/report.md` (Chinese) | 0 |

Server sequence (7 x B300; RSE_I2_ITER1_RUN = the iter-1 run dir that holds `runs/rse_hist/gen_00/loras/g00_t3_s00.safetensors`
and the S baseline `runs/rse_hist/baseline/gate/simple_math_pool/simple_math_pool.jsonl`):

    export RSE_MODEL=qwen3.5-9b RSE_I2_ITER1_RUN=$PWD/experiment_records/rse_iter1/qwen35-9b
    RSE_DRY_RUN=1 bash scripts/rse/i2_00_prepare.sh        # CPU checks only, stops before the guard
    bash scripts/rse/i2_00_prepare.sh
    bash scripts/rse/i2_01_screen.sh                       # stops after select; read screen/screening.json
    bash scripts/rse/i2_02_hconf.sh                        # after select (finalist frozen first); no-op after 'no finalist'
    bash scripts/rse/i2_03_confirm.sh                      # no-op after 'no finalist'
    bash scripts/rse/i2_04_gate.sh

Every script is resumable (rerun after an interruption: complete stages are verified and skipped, an incomplete one
continues its job dirs on the frozen shard layout) and refuses to start while another holds `$RSE_I2_OUT/.i2_lock`.
Completion records: `done/<step>.json`; per stage `score_complete.json` (hashes of stage spec, shards, deployed
adapters, every records file), throughput ledger `throughput.jsonl` and `gpu_hours.tsv` (every step, the build included, is charged all GPUs of the run).
Every stage re-checks the run lock (model, backend, grader, tokenizer fingerprint, H_dev and exclusions hashes, iter-2
config). Frozen records refuse a later change: `finalist.json` (sealed; screening.json hash, adapter file hash +
digest re-checked at every later stage; `select` never rewrites screening.json once it exists), `hconf/frozen.json`
(sealed; relative selection stage dir, selection seeds, the finalist record it was frozen under; cannot be (re)frozen
once the confirmation stage exists), confirmation `counts.json`; the gate checks that the confirmation stage scored
the frozen finalist's and matched random's digests.

Laptop test (no GPU): `bash scripts/rse/i2_mock_e2e.sh all` (pass, reject, unresolved, no-finalist and the refusals:
selection/comparison overlap, H_conf before a finalist record, finalist digest changed, Hc_pool meeting a used role,
concurrent script (its preflight logs untouched), resume, dry run). Unit tests: `rse/tests/test_i2_pipeline.py` (real-mode
paths with a stub tokenizer, seed plan, records) and `rse/tests/test_i2_stage1.py`.

Step 0 (offline, CPU; results in research-plan/iter-2/step0/): `python -I rse/i2/cli.py step0-calibrate | step0-audit
| step0-probe` (see rse/i2/cli.py).

# iter-2 v3: LiveCodeBench (rse/lcb/, research-plan/iter-2/plan-v3-livecodebench.md, revision v3.1)

Data: LiveCodeBench release_v6 = `test.jsonl` + `test2..test6.jsonl` of `livecodebench/code_generation_lite` at
revision 0fe84c39 (1,055 problems, 2023-05-07 .. 2025-04-06; 880 in v5 + 175 in v6). `bash data/scripts/fetch_lcb.sh`
downloads them (~4.49 GB, resumable) into `data/raw/livecodebench/` and checks every SHA-256 against
`data/scripts/lcb_v6_sources.json`; `python3 -I data/scripts/normalize_lcb.py` writes `data/processed/lcb_v6.jsonl`
(ids `lcb/<question_id>`, public tests only), `lcb_v6_tests_index.json` (id -> file, byte offset, length, SHA-256 of
the raw line: the grader's only way to the hidden tests) and `lcb_v6_report.json`. The raw files are untrusted: only
json-parsed; every private-test payload was checked by opcode listing to be a pickled plain string (no global /
call), and the grader decodes it inside its sandbox with an unpickler that refuses every global. Paper B's
131-problem `livecodebench.jsonl` is untouched. The 17 problems of LiveCodeBench's ERRATA.md (multiple valid outputs,
interactive, erroneous tests) are flagged (`metadata.errata`) and in no role.

Split (`rse/data/sets_lcb.json`, `rse/data/sealed/lcb_sealed_test_ids.json`; `rse/lcb/sets.py` has the rule text):
L_T 456 (the newest whole contests, cut at 2024-07-27, the smallest such set with >= 455; manifest: per-id hashes
only), L_S 300 and L_E 282 (whole contests, stratified platform x difficulty x time tercile, seed 42; balance table:
`python -I rse/lcb/cli.py split --md`). One `rebalance` L_S <-> L_E is allowed after the health check, only when the
current health gate fails on the hard count (< 80 hard L_E items), and before any construction material or later record
(`<run>/build/`, `s_extra/`, `hard/frozen.json`, `eval/`, `eval_rest/`); `python -I rse/lcb/cli.py rebalance --run-dir R
--k K --direction S_to_E --reason TEXT` (the exact command is printed in `analysis/health.md`) takes the run-dir lock,
records the new L_S / L_E hashes in the run lock (`lcb_rebalance`; every later step compares them, so another run dir
cannot silently inherit the moved split), writes the split manifest, re-exports the item files and voids
`done/health_{report,gate}.json`; then rerun `lcb_01_health.sh` (the complete health stage is skipped; report and gate are
recomputed on the new L_E). An interrupted rebalance is finished by rerunning the same command; `lcb_00_prepare.sh`
(`export-items --sync`) also re-exports item files that are stale only because of the recorded rebalance. L_T items
exist only after the final gate writes a sealed unseal record and `RSE_LCB_UNSEAL_TEST=1` is set
(`rse.lcb.items.check_unseal`; `sets.load_test` re-verifies the record file). No scoring stage or report parses an L_T
line of the normalised file (`sets.problems_meta`).

Health gate (plan table, step B): `health-report` writes `<run>/health/gate.json` (`pass`, `effective_pass`, `W_share`,
`T_share`, `n_hard`, `thresholds`, `failed`, `reasons`, `suggested_rebalance`, the health stage and split hashes);
`lcb_01_health.sh` EXITS 5 when it fails (W < 15%, T > 5%, < 80 hard L_E items). Every candidate-stage step refuses
while the current gate fails (`rse.lcb.health.lock`). The only way on without fixing it is the explicit, recorded user
decision `python -I rse/lcb/cli.py health-gate-override --run-dir R --accept W,T,hard --reason TEXT`
(`health/gate_override.json` + the run lock; valid only for that health stage and split).

Items (`$RSE_LCB_ITEMS_DIR`, default `experiment_records/rse_lcb_items`): the official LCB chat prompt (system
"You are an expert Python programmer..." + the generic question template, stdin or starter-code form), thinking on,
public tests in metadata, `reference` = the id. Grader (`rse/lcb/grade.py`): answer region = text after `</think>`,
program = the official `extract_code` (last two fence lines), official `run_test` on public + private tests, 6 s per
test, official global timeout; pass = every test > 0; truncated samples are T and never executed; an infrastructure
fault is a fault (`grading_faults.jsonl`, blocks the completion record), never W. Sandbox: Docker image
`rsi-eval-sandbox:0.1` (default, `--network none --read-only --cpus 1 --memory 8g` per worker) or the explicit
`RSE_LCB_SANDBOX=local` (`unshare -rn` / sandbox-exec + RLIMIT_AS; the official evaluator's own isolation level).

Efficiency: persistent grading workers (`RSE_LCB_GRADE_PROCS`, default min(48, usable CPUs / 2); pin it, it is in the
run lock); a problem's hidden tests are
decoded once per worker (problem -> worker by hash); identical (problem, program) pairs are executed once (also across
a resume, from `lcb_grades.jsonl`); grading starts when a response arrives and never holds a replica's request slot;
no BF continuation and no grading or decoding of cut answers; one server launch per stage. Items -> replicas: static
greedy longest-processing-time on the expected tokens per sample (health: a difficulty x platform prior; later stages:
the health stage's measured mean n_tok per item), longest expected requests dispatched first within a replica; a shared
cross-replica queue is NOT used (each job dir stays on its replica: within-replica comparison with the contemporaneous
zero adapters and fw01.gen's per-dir resume). Concurrency: `RSE_LCB_CONCURRENCY` requests per replica (n = 2 sequences
each; default 64 for the health stage, lowered at prepare when the card's KV pool is too small,
`rse.lcb.config.serving_plan`: 24 on an 80 GB H800; prepare refuses to guess without a GPU memory reading) is in the
run lock. During generation vLLM's `/metrics` is
sampled every `RSE_LCB_PROBE_S` (30) s into `<stage>/metrics_probe.jsonl`; health.md prints running / waiting
sequences, KV usage, preemptions, tokens/s and an EVAL CONCURRENCY RECOMMENDATION, applied (result-neutral) only via
`python -I rse/lcb/cli.py set-eval-concurrency --run-dir R --value N --reason TEXT` before `lcb_03_eval.sh`.

| script | what | GPU-h |
|---|---|---|
| `lcb_00_prepare.sh` | raw hashes and normalisation check (once; `RSE_LCB_REVERIFY=1` repeats them), split re-derived, item export / verify / re-export after the recorded rebalance (`export-items --sync`), grader self-check (20 L_S problems, `analysis/grader_selfcheck.json`), run lock (grader identity + its image id, concurrency for the detected card, the split hashes); `RSE_DRY_RUN=1` = all checks, no lock | 0 |
| `lcb_01_health.sh` | guard v3 calibration; health = zero adapter x L_S u L_E (582) x 4 samples (blocks 0-1) at 80k = 2,328 trajectories, token ids kept; `analysis/health.{json,md}` (C/W/T by role / platform / difficulty, 16k/32k/64k/80k prefixes, token percentiles, hard / mixed counts, measured trajectories per GPU-h, tokens/s and idle share per replica, grading CPU-s per sample, the serving probe and the eval-concurrency recommendation, the gate table, the rebalance suggestion), `health/gate.json` and `health_w_audit.jsonl` (30 W items for the manual defect audit); exit 5 when the health gate fails | 8 x H800, unmeasured: ~1 + ~35-75 (7 x B300 plan: ~0.5 + ~15-25) |

The L_E health samples ARE the hard-set selection samples (seed blocks 0-1); every comparison stage starts at block 2
(`rse.lcb.score.run` refuses lower blocks on L_E). Candidate stages: `scripts/rse/README_lcb_stage.md`.

Server sequence (8 x H800, GPUs 0-7; the full operator guide is `scripts/rse/RUNBOOK_lcb.md`):

    bash data/scripts/fetch_lcb.sh                      # or copy data/raw/livecodebench; verifies all six hashes
    python3 -I data/scripts/normalize_lcb.py --check    # must print OK against the committed split's source hashes
    export RSE_MODEL=qwen3.5-9b RSE_GPUS=0,1,2,3,4,5,6,7 RSE_LCB_GRADE_PROCS=24   # Docker + rsi-eval-sandbox:0.1 required
    unset CUDA_VISIBLE_DEVICES RSE_LCB_CONCURRENCY      # prepare sizes the concurrency for the card (24) and locks it
    RSE_DRY_RUN=1 bash scripts/rse/lcb_00_prepare.sh
    bash scripts/rse/lcb_00_prepare.sh
    bash scripts/rse/lcb_01_health.sh                   # exit 5 = health gate failed; read analysis/health.md

Laptop: `RSE_MOCK=1 RSE_GPUS=0,1,2 RSE_LCB_OUT=/tmp/x bash scripts/rse/lcb_00_prepare.sh && ... lcb_01_health.sh`;
tests `rse/tests/test_lcb_data.py`, `rse/tests/test_lcb_health.py` (real grader on tiny and real problems, fw01.gen
gen_block with the installed grader against a fake HTTP layer, real item files with a stub tokenizer).
