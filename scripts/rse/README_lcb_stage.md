# LiveCodeBench v6 stage after the health check (rse/lcb/stage.py, build.py, report.py)

Plan: research-plan/iter-2/plan-v3-livecodebench.md (revision v3.1) with the later decisions: no screening step,
ONE generation cap of 80k = 81,920 tokens (health / selection and evaluation), two candidates gated together at
one-sided 97.5% (Bonferroni). The data split, grading and the health stage are the data engineer's
(`rse/lcb/{config,sets,items,grade,score,health,cli}.py`, `lcb_00_prepare.sh`, `lcb_01_health.sh`); the offline
calibration is `rse/lcb/calibrate.py` (another owner, called by `stage.py calibrate`).

Hardware: 8 x H800 (80 GB, GPUs 0-7). GPU-hours below are H800 GPU-hours, a-priori and unmeasured (arithmetic in
`RUNBOOK_lcb.md` section 1); once the health stage has run, the estimate line each script prints is the number to use.

| script | what | H800 GPU-h (estimate) |
|---|---|---|
| `lcb_02_build.sh` | hard-check (L_E hard count >= 80, else stop: re-split S/E once before construction, or `RSE_LCB_ACCEPT_SHORT_HARD=1`); calibrate (non-blocking); optional `RSE_LCB_S_EXTRA=1` s-extra (L_S x 4 more samples, 80k); build T1 / C1 / R-T1 / R-C1 (+ F1 if `RSE_I2_ITER1_RUN`); T1 split over GPUs 0-1 (`RSE_LCB_T1_GPUS`), C1 one model per card on GPUs 2-7 (fallback `RSE_LCB_C1_GPUS_PER_REPLICA=2`) | build ~16-20 (~2-2.5 h wall x 8 GPUs; the B300 guess was 1 h); s-extra ~0.5 x the health stage |
| `lcb_03_eval.sh` | hard-freeze, eval on the frozen hard set at 80k (default 8 / 8 / 16: T1, R-T1, C1, R-C1 x 8 + zT, zC x 8 = 48 per item); optional `RSE_LCB_ALL_LE=1` eval-rest (descriptive, off by default) | ~230 items x 48 ~ 11,000 traj = ~4.7 x the health stage or more (~165-350+ before measurement); printed before the server from the health stage's measured rate |
| `lcb_04_gate.sh` | G1 per candidate, run verdict, `analysis/gate.json`, `analysis/report.md` | 0 |

Rules (checked in code): construction reads only L_S (health + s_extra samples); hard set = L_E items with >= 1 W
among the 4 health samples (blocks 0-1); comparison samples use blocks >= 2; zT (blocks 2-5) and zC (6-9) are
pooled into a 16-sample reference; T1 / R-T1 (/ F1) share zT's blocks, C1 / R-C1 zC's; sample counts are added to
the run lock (`lcb_eval_counts`) before the first evaluation trajectory (`RSE_LCB_COUNTS='{"cand_samples": ..,
"random_samples": .., "ref_samples": .., "ni_margin_points": ..}'` to change them, after reading `calibration/`).
G1 (pass first): L lower > 0 and (cand - random) dC lower > 0 and dT upper <= 3 -> pass; dC upper < +5 -> reject;
else unresolved. A candidate that was never built (construction failure, unmatched random pair, over cap) is not
evaluated and is reported as `construction_failed` / `not_built`, never as a zero-edit reject. Run verdict: pass if
any evaluated candidate passes (listed), `reject` if both were evaluated and reject, `reject_partial` if the evaluated
one rejects and the other was not built, else unresolved; `no_usable_candidate` if neither was built (eval is a no-op).
16k / 32k / 64k prefix readouts and the "effect at the 64k prefix but not at 80k" flag are descriptive.

Preconditions checked in code (2026-12-10 audit): s-extra and build refuse unless `<run>/health/gate.json` says the
health gate passed (W >= 15%, T <= 5%, >= 80 L_E hard items) or the user explicitly decides to go on with
`RSE_LCB_ACCEPT_HEALTH_GATE=1` (recorded in the run lock as `lcb_health_gate_override` and in candidates.json; later steps honour the record without the env), or the recorded `rse/lcb/cli.py health-gate-override` (also accepted as the short-hard acceptance at hard-check; `RSE_LCB_ACCEPT_SHORT_HARD=1` covers a hard-only failure); they
need a hard-check record of the same health stage and L_E list; build and eval refuse when the exported item files
are not of the current split (after the one-time S/E rebalance: rerun `lcb_00_prepare.sh`); hard-freeze enforces
the 80-item minimum; the gate checks the counts against the run lock and needs `--n-boot >= 2000` in real runs.
Build: every construction text is encoded once in the main thread before the T1 || C1 threads start; T1 loads its
model before waiting and C1 computes only after T1's load, so no model load overlaps a forward pass;
`RSE_LCB_BUILD_SERIAL=1` builds T1 then C1. On cards under 120 GiB (H800) T1's model is split evenly over 2 GPUs
(`RSE_LCB_T1_GPUS` overrides) and C1 runs on the rest; both begin with a preflight pass on their longest text, so an
out-of-memory failure stops the build within minutes with the fallback named (operator table: `RUNBOOK_lcb.md`
section 2). T1 skips C samples without an answer region (counted in
`material.t1_skipped`); a T1 module with ||dW|| = 0 after training is an infrastructure error.

Server sequence (after `lcb_00_prepare.sh` and `lcb_01_health.sh`, which must keep token ids; the full operator sequence from a fresh clone is `scripts/rse/RUNBOOK_lcb.md`):

    export RSE_MODEL=qwen3.5-9b RSE_GPUS=0,1,2,3,4,5,6,7 RSE_LCB_GRADE_PROCS=24   # same values as at prepare
    # optional: RSE_I2_ITER1_RUN=<iter-1 run dir> for the descriptive F1
    bash scripts/rse/lcb_02_build.sh       # exit 7 = < 20 mixed L_S items: rerun with RSE_LCB_S_EXTRA=1
    #   read <run>/calibration/calibration.md; set RSE_LCB_COUNTS if 8/8/16 is not enough
    RSE_DRY_RUN=1 bash scripts/rse/lcb_03_eval.sh   # prints the GPU-hour estimate, starts no server
    bash scripts/rse/lcb_03_eval.sh
    bash scripts/rse/lcb_04_gate.sh

Laptop: `bash scripts/rse/lcb_mock_e2e.sh all` (pass, reject, unresolved (+ the optional all-L_E stage), build-fail,
partial (one construction failed: reject_partial), short-hard, refusals incl. the health-gate refusal / override), `... integration` (pass on the real rse.lcb layer). Unit tests: `rse/tests/test_lcb_stage.py`.
