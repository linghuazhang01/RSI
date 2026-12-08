# --- exploration round 13
wrong_ids = [item['id'] for item in api.screen_results(filter='wrong', limit=5)]
right_ids = [item['id'] for item in api.screen_results(filter='right', limit=5)]
wrong_id = wrong_ids[0]
right_id = right_ids[0]
modules_to_use = [
    'layers.31.mlp.down_proj',
    'layers.30.mlp.down_proj',
    'layers.27.mlp.down_proj',
    'layers.27.self_attn.q_proj',
    'layers.23.self_attn.q_proj',
    'layers.19.self_attn.q_proj',
]
lora = api.new_lora()
for mod in modules_to_use:
    # Get activation handles
    acts_w = api.acts(mod, ids=wrong_id, k=1)
    acts_r = api.acts(mod, ids=right_id, k=1)
    
    w_handle = acts_w['handle']
    r_handle = acts_r['handle']
    
    # Get direction vector (wrong -> right)
    w_out_mean = w_handle + '.out_mean'
    r_out_mean = r_handle + '.out_mean'
    
    direction_vec = api.direction(w_out_mean, r_out_mean)
    print(f"\n{mod}: direction norm={direction_vec['norm']:.4f}, vector={direction_vec['vector']}")
    
    # Apply from_direction with alpha=1.0
    # from_direction(lora, module, direction, key, alpha)
    # direction: output side vector ref (length out)
    # key: input side vector ref (length in)
    # Actually looking at the docs, from_direction uses direction (output) and key (input)
    # Let me use the out_mean as direction and in_mean as key
    
    direction_vec = api.direction(w_out_mean, r_out_mean)
    key_vec = api.direction(w_handle + '.in_mean', r_handle + '.in_mean')
    
    lora = api.from_direction(lora, mod, direction_vec['vector'], key_vec['vector'], alpha=1.0)
# --- exploration round 15
result = api.save_edit(lora, 'math_reasoning_v1')
# --- exploration round 23 (call failed after this point)
top_modules = [
    'layers.31.mlp.down_proj',
    'layers.30.mlp.down_proj',
    'layers.27.self_attn.q_proj',
    'layers.23.self_attn.q_proj',
]
wrong_id = api.screen_results(filter='wrong', limit=1)[0]['id']
right_id = api.screen_results(filter='right', limit=1)[0]['id']
lora = api.new_lora()
for mod in top_modules:
    # Get direction from wrong to right
    acts_w = api.acts(mod, ids=wrong_id, k=1)
    acts_r = api.acts(mod, ids=right_id, k=1)
    
    w_out_mean = acts_w['handle'] + '.out_mean'
    r_out_mean = acts_r['handle'] + '.out_mean'
    direction_vec = api.direction(w_out_mean, r_out_mean)
    
    w_in_mean = acts_w['handle'] + '.in_mean'
    r_in_mean = acts_r['handle'] + '.in_mean'
    key_vec = api.direction(w_in_mean, r_in_mean)
    
    print(f"\n{mod}: direction norm={direction_vec['norm']:.4f}")
    
    # Apply from_direction with alpha=0.5
    lora = api.from_direction(lora, mod, direction_vec['vector'], key_vec['vector'], alpha=0.5)
# --- exploration round 24 (call failed after this point)
api.save_edit(lora, 'math_reasoning_v9')['lora']
# --- exploration round 25 (call failed after this point)
lora_v1 = api.load_edit('math_reasoning_v1')['lora']
lora_v9 = api.load_edit('math_reasoning_v9')['lora']
combined = api.combine([lora_v1, lora_v9], weights=[1.0, 1.0])
api.save_edit(combined, 'math_reasoning_combined')['lora']
# --- exploration round 30 (call failed after this point)
combined = api.load_edit('math_reasoning_combined')['lora']
api.save_edit(combined, 'math_reasoning_final')['lora']
