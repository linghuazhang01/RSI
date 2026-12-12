"""TACO-Verified construction set T_S of the 32k-budget code experiment (LiveCodeBench v6 stays evaluation-only).

config  constants (shared names with data/scripts/normalize_taco.py, selection policy, locations)
sets    leakage control against every LiveCodeBench release_v6 problem, selection, manifest rse/data/sets_taco.json
items   item files of T_S in the rse.lcb item format (unchanged prompt builder and grader)
cli     python -I rse/taco/cli.py <subcommand>
Server workflow: scripts/rse/taco_00_prepare.sh.
"""
