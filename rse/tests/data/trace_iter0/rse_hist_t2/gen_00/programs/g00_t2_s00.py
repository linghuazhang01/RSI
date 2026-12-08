CONSTRUCTION_NOTE = {
    "诊断": "准确率39.85%,59.7%截断,50项全错,10项不稳定,280项全对。检查layers.15-19的MLP down_proj层,发现对数学推理重要且top singular方向对齐良好(intruder_mean=1.0)。",
    "假设": "在中间层MLP down_proj施加小扰动(0.05倍top singular方向),可能帮助模型更稳定地完成数学推理。",
    "构造": "对layers.15-19的mlp.down_proj各5模块,api.scale_singular对top singular方向(scale idx=0)乘0.05因子,rank=1。总rel_norm=0.115,最大单模块rel_norm=0.059。",
    "自检": "api.inspect确认check_ok=True,check_errors=[],intruder_mean=1.0,各模块rel_norm<0.1,rank=1<64。",
    "预期": "gain: +5-10 points; length: same"
}

def main(api):
    lora_handle = api.load_edit('math_improvement_lora')['lora']
    return {"lora": lora_handle, "note": "CONSTRUCTION_NOTE at module level: 5 keys (诊断/假设/构造/自检/预期). LoRA: layers.15-19 mlp.down_proj, rank=1, scale=0.05, intruder_mean=1.0."}
