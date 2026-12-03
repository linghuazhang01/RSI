# RSIModelEdit: Paper B, Recursive Self-Edit

The current model M_g writes a LoRA / weight edit for itself; an accepted edit gives M_{g+1}, which writes the next one.

| Path | What |
|---|---|
| `lora_code/` | Paper B code (`./run_rsi.sh --paper B`) |
| `eval/rsicore/` | shared runtime, same as on branch `quota` |
| `data/`, `simple_data/` | datasets and splits |
| `plan/` | plans and run configs (`plan/configs/B_*`, `plan/configs/run/B_*`) |
| `plan/research/self-lora/`, `plan/research/self-lora-edit/` | Paper B research notes, gap audits, ARR plan |
| `paper/` | paper sources (own git repo, not tracked here) |

Branch `edit` holds Paper B only. Paper A (self-quantization, `edit_code/`) is on branch `quota`, checked out in `../RSIModelQuota`. Branch `main` keeps the joint history up to the split (a8a1b88).
