def main(api):
    """
    LoRA construction to improve math problem solving accuracy.
    
    Diagnosis: The model has 39.85% accuracy with 60% truncation rate.
    Wrong items are cut off during thinking, suggesting the model generates
    too much verbose thinking before reaching the answer.
    
    Hypothesis: Amplifying MLP down_proj activations and pushing toward
    correct activation directions will help the model compute more strongly
    and reach answers faster.
    
    Construction: Applied from_direction + scale_singular to layers 10, 20, 30
    MLP down_proj modules. Used 5 right vs 5 wrong item activations to compute
    direction vectors. Amplified top 4 singular directions by 8%.
    
    Self-check: LoRA passes all checks, max rank 5, total rel_norm 0.00708,
    intruder_mean 0.8146 (directions aligned with existing singular vectors).
    
    Expected: gain: +2-4 points, length: same (model should still get cut but
    more often with correct answers)
    """
    
    # Load the pre-constructed LoRA
    lora_handle = api.load_edit('lora_final')['lora']
    
    return {"lora": lora_handle, "note": "MLP down_proj layers 10,20,30: from_direction + scale_singular to amplify activations toward correct computation patterns"}

CONSTRUCTION_NOTE = {
    "诊断": "模型39.85%准确率，60%截断率。错误项在思考阶段被截断，说明模型生成过多冗长思考才到达答案。",
    "假设": "放大MLP down_proj激活并推向正确激活方向，帮助模型更强地计算并更快到达答案。",
    "构造": "对layers 10,20,30的mlp.down_proj应用from_direction + scale_singular。使用5个正确vs5个错误项的激活计算方向向量。放大前4个奇异方向8%。",
    "自检": "LoRA通过所有检查，最大秩5，总相对范数0.00708，内聚均值0.8146（方向与现有奇异向量对齐）。",
    "预期": "gain: +2-4 points, length: same"
}
