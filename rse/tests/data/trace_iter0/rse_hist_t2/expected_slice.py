# --- exploration round 17
lora3 = api.new_lora()
modules = [
    'layers.15.mlp.down_proj',
    'layers.16.mlp.down_proj',
    'layers.17.mlp.down_proj',
    'layers.18.mlp.down_proj',
    'layers.19.mlp.down_proj',
]
for module in modules:
    svd = api.svd(module, k=8)
    lora3 = api.scale_singular(lora3, module, svd['handle'], [0], 0.05)
print(f"Created LoRA3: {lora3}")
# --- exploration round 18
# literal handle 'L487' = lora3 (printed in round 17)
lora_handle = 'L487'
api.save_edit(lora_handle, 'math_improvement_lora')
