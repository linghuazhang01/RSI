"""iter-2 v3: LiveCodeBench release_v6 (research-plan/iter-2/plan-v3-livecodebench.md, revision v3.1).

config  constants (roles, caps, seed blocks, dataset tag)        sets    split + manifest rse/data/sets_lcb.json
items   item files of L_S / L_E (L_T only with an unseal record)  grade   code-execution grader (sandboxed)
score   scoring stage (thin layer over rse.i2.score)              health  step B health check + report
cli     python -I rse/lcb/cli.py <subcommand> (other subcommands are registered by rse.lcb.stage.register)
"""
