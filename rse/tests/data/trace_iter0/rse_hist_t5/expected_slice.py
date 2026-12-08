# --- exploration round 10
wrong_items = api.screen_results(filter='wrong', limit=10)
right_items = api.screen_results(filter='right', limit=10)
# --- exploration round 28
lora = api.new_lora()
full_layers = [3, 7, 11, 15, 19, 23, 27, 31]
for layer in full_layers:
    mod_q = f'layers.{layer}.self_attn.q_proj'
    mod_o = f'layers.{layer}.self_attn.o_proj'
    
    svd_q = api.svd(mod_q, k=4)['handle']
    svd_o = api.svd(mod_o, k=4)['handle']
    
    lora = api.scale_singular(lora, mod_q, svd_q, [0, 1], 0.7)['lora']
    lora = api.scale_singular(lora, mod_o, svd_o, [0, 1], 0.7)['lora']
wrong_id = wrong_items[0]['id']
right_id = right_items[0]['id']
for layer in [3, 7]:
    for proj in ['q_proj', 'o_proj']:
        mod = f'layers.{layer}.self_attn.{proj}'
        wrong_acts = api.acts(mod, ids=[wrong_id], k=1)
        right_acts = api.acts(mod, ids=[right_id], k=1)
        
        dir_out = api.direction(wrong_acts['handle'] + '.out_mean', right_acts['handle'] + '.out_mean')
        dir_in = api.direction(wrong_acts['handle'] + '.in_mean', right_acts['handle'] + '.in_mean')
        
        lora = api.from_direction(lora, mod, dir_out['vector'], dir_in['vector'], alpha=0.05)['lora']
lora = api.scale(lora, 0.98)
handle = api.save_edit(lora, 'lora_math_trunc_fix')
# --- exploration round 29
lora = api.load_edit('lora_math_trunc_fix')
lora = api.scale(lora, 0.58)
handle = api.save_edit(lora, 'lora_math_trunc_fix_final')
# --- exploration round 30
lora = api.load_edit('lora_math_trunc_fix_final')
lora = api.scale(lora, 0.995)
handle = api.save_edit(lora, 'lora_final_candidate')
