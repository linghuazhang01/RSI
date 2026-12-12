"""Lazy bridge to the iter-0 package rse/ (research-plan/iter-0). rse.hooks is imported only for a launch whose
config has an `rse:` block (rse.config sets FW01_MODEL on import, which must never happen in a Paper B / FW-01
launch). rchain (rse/rchain): a launch whose rse.stage is 'rchain' gets rse.rchain.hooks (the same interface)."""


def hooks(cfg):
    if not (cfg or {}).get("rse"):
        return None
    if (cfg.get("rse") or {}).get("stage") == "rchain":
        from rse.rchain import hooks as rchain_hooks
        return rchain_hooks
    from rse import hooks as rse_hooks
    return rse_hooks
