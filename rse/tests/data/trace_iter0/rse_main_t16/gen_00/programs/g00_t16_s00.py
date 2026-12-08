def main(api):
    """
    Final LoRA for math reasoning improvement.
    Built from discriminative activation directions between wrong and right items.
    """
    # Load the combined LoRA that was saved during exploration
    lora_handle = api.load_edit('math_reasoning_final')['lora']
    
    # Verify the LoRA passes checks
    inspect_result = api.inspect(lora_handle)
    if not inspect_result['check_ok']:
        print(f"LoRA check failed: {inspect_result['check_errors']}")
        return {"lora": None, "note": "LoRA check failed"}
    
    return {"lora": lora_handle, "note": CONSTRUCTION_NOTE["诊断"] + "\n\n" + CONSTRUCTION_NOTE["假设"] + "\n\n" + CONSTRUCTION_NOTE["构造"] + "\n\n" + CONSTRUCTION_NOTE["自检"] + "\n\n" + CONSTRUCTION_NOTE["预期"]}

CONSTRUCTION_NOTE = {
    "诊断": "Analyzed 500 training items: 39.85% avg accuracy, 59.7% truncation rate. Wrong items have 139 tokens vs right items 53 tokens. Most discriminative modules are layers 31,30,27,23 (down_proj and self_attn.q_proj) with contrast norms up to 62.",
    "假设": "Wrong items have longer, more verbose thinking traces in late layers. Pushing activations from wrong→right should make reasoning more concise and converge faster to correct answers.",
    "构造": "Used api.from_direction on 4 modules (layers.31/30/27/23 mlp.down_proj and self_attn.q_proj) with alpha=0.5. Combined two from_direction LoRAs. Final LoRA has 6 modules, rank 1 each, total_rel_norm=0.039340.",
    "自检": "LoRA passes all sandbox checks (check_ok=True), max_rank=1, total_rel_norm=0.039340 <= 0.1, all rel_norm < 0.12.",
    "预期": "gain: +0.5-1.0 points by reducing truncation and improving convergence; length: shorter"
}
