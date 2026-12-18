"""Decision rule shipped with exp_f_ctc_only (pure 11 CTC heads).
The checkpoint alone scores 1/5 on manual voices with strict decoding; adding this
rule (threshold chosen on validation only) gives 4/5. Fails idgham-h-g.
"""
RK_THRESHOLD = 0.10

def apply_rk_rule(decision: dict, rk_w: float) -> dict:
    """If the rikhw weight at the meem slot >= threshold, mark concealment (ikhfa)."""
    if rk_w >= RK_THRESHOLD:
        decision = dict(decision, realization="ikhfa_shafawi", rule="rk>=0.10")
    return decision
