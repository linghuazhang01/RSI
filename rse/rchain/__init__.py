"""rchain: recursive self-write chain on Qwen3.5-9B at a fixed budget of 32,768 generated tokens.

Per generation g the current model M_g (= M_0 plus every accepted edit, merged) answers its screen role (diagnosis),
writes K = 8 candidate programs that construct low-rank edits of its own weights (lora_code sessions-only launch with a
closed-loop probe tool), the candidates are filtered by their probe readout, the top 3 (each with its matched random)
are gated on a fresh held-out fold, the best accepted edit is merged into the weights and the merged model writes the
next generation. The final evaluation (once, after the chain stopped) compares M_final, R_final (the matched randoms)
and M_0 on the final role in one concurrent stage.

Module map (python -I rse/rchain/cli.py <cmd> --domain math|code --chain-dir R ...):

    config    constants, config_digest, environment switches
    paths     ChainPaths / GenPaths / FinalPaths (the run-dir layout)
    roles     RchainDomain (screen / fold / final roles, scoring, records, health view) and the role helpers
    folds     math gate folds G_1..G_5 (manifest rse/data/sets_rchain_math.json) and their item export
    lock      chain lock and generation locks
    health    health / diagnosis stage, diagnosis table, probe subset, H_g / V_g freeze
    gate      gate layout, scoring, acceptance rule, accept.json
    merge     merge of an accepted edit (fp32 -> bf16 checkpoint), model.json, edits store
    record    the sealed chain record chain.json
    driver    the generation state machine (resumable), next_generation / stop_state / loop
    estimate  GPU-hour estimates (unmeasured priors)
    pack      the small bundle to send back after a generation
    mock      laptop-only switches (RSE_RCHAIN_MOCK_*) and the mock quality plan
    cli       the command line (modules register their commands)

Part B (probe, hooks, experience, sessions, filter) and Part C (taco_folds, views, cards, notes, final) live in the same
package and are called through the interfaces of the rchain specification.
"""
