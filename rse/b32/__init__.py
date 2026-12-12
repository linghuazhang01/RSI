"""b32: self-produced edits judged at a fixed budget of 32,768 generated tokens, two domains (code, math), generation 1.

On Qwen3.5-9B the base model rarely finishes wrong; its failures are truncations. b32 therefore evaluates every stage at
one cap of 32,768 tokens, counts a truncation as a failure, and counts a truncated -> correct conversion as a gain.

Module map (${RSI_PYTHON:-~/venvs/rsi-gpu/bin/python} -I rse/b32/cli.py <cmd> --domain code|math --run-dir R ...):

    config     shared constants, the a-priori serving concurrency (all-truncate KV bound), config_digest
    common     run-dir paths, hashing, sealed records, CLI argument helpers, the run-dir lock
    domain     Domain interface: CodeDomain (construction T_S = TACO-Verified, rse.taco; evaluation L_E of LiveCodeBench
               v6; L_S unused in generation 1, L_T sealed) and MathDomain (DAPO pool, E_a / E_b minus the known
               defective gold answers); ids, items, scoring (rse.lcb.score / rse.i2.score), records
    lock       run lock (iteration 'b32', domain, generation, concurrency locked at prepare), guard calibration
    health     health / selection stage(s) (zero adapter, 4 samples, S u E; code: health = L_E, health_s = T_S), report, health gate, override, the frozen
               headroom set H (E items with >= 1 non-C selection sample) and V = E \\ H, GPU-hour estimates
    build      T1 / C1 + matched randoms from S only (rse.lcb.build with a b32 profile)
    evaluate   H stage (zero references zT / zC, candidates, randoms), solved-item guard on V, 64k follow-up
    gate       per-candidate verdicts (Bonferroni 97.5% bounds), report
    calibrate  0-GPU simulation of the gate
    cli        the command line
"""
