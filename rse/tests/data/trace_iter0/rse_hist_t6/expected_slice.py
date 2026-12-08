# --- exploration round 28
right_items = api.screen_results(filter='right', limit=5)
wrong_items = api.screen_results(filter='wrong', limit=5)
right_id = right_items[0]['id']
wrong_id = wrong_items[0]['id']
lora = api.new_lora()
layers = [10, 20, 30]
svd_handles = {}
for layer in layers:
    module = f"layers.{layer}.mlp.down_proj"
    svd = api.svd(module, k=8)
    svd_handles[layer] = svd
for layer in layers:
    module = f"layers.{layer}.mlp.down_proj"
    try:
        acts_wrong = api.acts(module, ids=[wrong_id], k=2, source='prompt')
        acts_right = api.acts(module, ids=[right_id], k=2, source='prompt')
        
        if acts_wrong and acts_right:
            # Create direction from wrong to right (output side)
            dir_result = api.direction(acts_wrong['handle'] + '.out_mean', acts_right['handle'] + '.out_mean')
            
            # Use from_direction to push toward the right direction
            lora = api.from_direction(lora, module, dir_result['vector'], acts_right['handle'] + '.in_mean', 0.1)
            
            # Also amplify the singular directions
            lora = api.scale_singular(lora, module, svd_handles[layer]['handle'], list(range(4)), [1.05, 1.05, 1.05, 1.05])
            
            print(f"Applied from_direction + scale_singular to {module}")
    except Exception as e:
        print(f"Error for {module}: {e}")
api.save_edit(lora['lora'], 'lora_combined_small')
# --- exploration round 30
lora = api.load_edit('lora_combined_small')
api.save_edit(lora['lora'], 'lora_final')
