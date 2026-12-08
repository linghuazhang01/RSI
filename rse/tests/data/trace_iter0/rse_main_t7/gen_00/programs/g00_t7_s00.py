def main(api):
    lora_handle = api.load_edit('early_mlp_down_proj_cut_to_finished')
    return {"lora": lora_handle, "note": "early_mlp_down_proj_cut_to_finished: direction from cut-off to finished items on layers.2.mlp.down_proj, rank 1, rel_norm=0.0037"}

CONSTRUCTION_NOTE = {
    "诊断": "50个错误样本中224个完全错误（cut=thinking, finish=length），说明思考被截断。正确样本激活方差更分散（pc_var第二主成分0.37-1.38 vs 0.17-0.90）。",
    "假设": "模型过度依赖单一激活模式导致循环或截断。通过方向引导鼓励更分散的激活，帮助更快收敛。",
    "构造": "api.direction计算截断与正确样本激活差异，api.from_direction在layers.2.mlp.down_proj（早期MLP有+0.67潜力）创建LoRA，alpha=0.5。rank=1,rel_norm=0.0037,intruder_mean=0.47。",
    "自检": "api.inspect:check_ok=True,check_errors=[],rel_norm<<0.1，仅layers.2.mlp.down_proj，符合约束。",
    "预期": "gain: +0.5-1.5 points, length: same"
}
