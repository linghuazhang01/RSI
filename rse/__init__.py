"""rse: research-plan/iter-1 (recursive self-weight-editing with attribution-based experience notes; iter-0 redone with
corrected measurement: degeneracy guard v3, independently scored random directions, validity gate, 64k S diagnostics,
pooled zero-adapter reference with drift check, construction traces, enforced note rules).

Stage A, generation 0, candidate level (no acceptance, no recursion): history pool (8 editor + 8 matched random,
scored on E_a) -> attribution cards -> evidence ledger -> experience notes written by M_0 -> main comparison
(raw-native / attr / random-attr, interleaved, scored on E_b) -> analysis, gate 0 and the pre-registered decision rules.
Entry point: python -I rse/cli.py <stage> (scripts/rse/*.sh run the stages on 7 GPUs; every stage has --mock).
"""
