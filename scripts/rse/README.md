# iter-0 run scripts (rse/, research-plan/iter-0/plan.md v3)

7 x B300 (GPUs 0-6). Model: `RSE_MODEL=qwen3.5-9b` (default) or `qwen3.8-27b`. Outputs: `$RSE_OUT`
(default `experiment_records/rse_iter0/<model>/`). Every stage is resumable (rerun the same script); every stage
runs on a laptop with `RSE_MOCK=1`.

Before the first stage: download Qwen3.5-9B (`./download_models.sh qwen3.5-9b`, revision pinned; 32 layers, context
262,144, served at 131,072), then the smoke step re-checks the context on the downloaded checkpoint.

| # | command | what | GPU-h (plan §6 estimate, 9B) |
|---|---|---|---|
| 0 | `bash scripts/rse/00_smoke.sh` | P set, 2 sessions per editor arm, S answered once (500 x 4), five checks; stops on any failure, and asks the user if throughput is > 30% above 0.0015 GPU-h / trajectory | ~1 + 3 (S answers) |
| 1 | `bash scripts/rse/01_history_sessions.sh` | 8 no-experience sessions on S (construction notes) | ~1.5 (part of the "editor sessions ~6" row) |
| 2 | `bash scripts/rse/02_score_ea.sh` | 8 candidates + 8 matched random on E_a (300 x 2), zero adapter on every replica, parent x8, M_0 topic labels | 14 + 6.5 + 3.5 = ~24 |
| 3 | `bash scripts/rse/03_cards_notes.sh` | attribution cards, ledger, M_0's experience notes (script-checked, <= 3 re-prompts), the arms' experience | < 1 |
| 4 | `bash scripts/rse/04_main_sessions.sh` | 12 raw-native + 12 attr sessions, one launch, interleaved per replica | ~3-4 |
| 5 | `bash scripts/rse/05_score_eb.sh` | 36 candidates on E_b (300 x 2), zero adapter on every replica, parent x8 | 32 + 6.5 + 3.5 = ~42 |
| 6 | `bash scripts/rse/06_analyze.sh` | readouts, paired bootstrap, D1 / D2, §3 diagnostics, §4 decision report (`analysis/report.md`) | 0 |
| | total | | ~76 (~87 with the 15% reserve) |

Measured wall time x GPUs per stage is appended to `$RSE_OUT/gpu_hours.tsv`; after stage 0 replace the estimate with
`smoke/report/smoke_report.json` -> `throughput.measured_gpu_h_per_trajectory`.

Laptop test of all stages: `bash scripts/rse/mock_e2e.sh` (mock numbers are synthetic, the report says so).
Unit tests: `python3 -I -m pytest -q rse/tests`.

Notes
- Stages 1-6 refuse to start unless the smoke report passed (`RSE_SKIP_SMOKE_CHECK=1` overrides; do not use it for
  the real run).
- `collect` runs once per score dir (`RSE_RECOLLECT=1` forces); `03` never rebuilds finished cards
  (`RSE_REDO_CARDS=1`, never after stage 4 started: the experience the main arms read must stay fixed).
- The sealed test ids (`rse/data/sealed/sealed_test_ids.json`) are read only by the access-isolation probe.
