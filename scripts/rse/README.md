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
