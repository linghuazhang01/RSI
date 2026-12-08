# --- exploration round 23
lora_handle = api.new_lora()['lora']
finished_ids = [x['id'] for x in api.screen_results(filter='right', limit=3)]
cut_ids = [x['id'] for x in api.screen_results(filter='wrong', limit=3)]
finished_acts = [api.acts('layers.2.mlp.down_proj', ids=fid, k=4) for fid in finished_ids]
cut_acts = [api.acts('layers.2.mlp.down_proj', ids=cid, k=4) for cid in cut_ids]
finished_refs = [acts['handle'] + '.out_mean' for acts in finished_acts]
cut_refs = [acts['handle'] + '.out_mean' for acts in cut_acts]
dir_result = api.direction(finished_refs[0], cut_refs[0])
cut_key_ref = cut_acts[0]['handle'] + '.in_mean'
lora = api.from_direction(lora_handle, 'layers.2.mlp.down_proj', dir_result['vector'], cut_key_ref, alpha=0.5)
api.save_edit(lora, 'early_mlp_down_proj_cut_to_finished')
