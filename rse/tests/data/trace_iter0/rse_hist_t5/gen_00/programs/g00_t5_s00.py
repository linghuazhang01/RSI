def main(api):
    """Main entry point for the LoRA candidate."""
    handle = api.load_edit('lora_final_candidate')
    return {"lora": handle, "note": "LoRA with 16 self_attn modules in full-attention layers, rank 3, rel_norm=0.09956"}


CONSTRUCTION_NOTE = {
    "诊断": "模型在数学问题上存在60%截断率。错误答案平均token数105远高于正确答案67，表明模型过度思考导致截断。",
    "假设": "缩放self_attn模块前2个奇异值可减少生成冗长推理的倾向。从错误到正确模式的激活方向修正可改善推理路径。",
    "构造": "在完整注意力层3,7,11,15,19,23,27,31的self_attn.q_proj和o_proj上，将前2个奇异值缩放0.7倍。在层3和7添加从错误到正确的激活方向修正(alpha=0.05)。整体缩放0.995以满足rel_norm<=0.1限制。",
    "自检": "total_rel_norm=0.09956<0.1, max_rank=3, check_ok=True, intruder_mean=0.9158, 16个模块",
    "预期": "gain: +0.02 points, length: shorter"
}
