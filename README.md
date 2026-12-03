# RSIModelQuota: Paper A, self-quantization

The frozen BF16 model M_0 writes mixed-precision quantization configs for its own linear weights at one fixed size; KL to M_0 on a fixed set decides each generation.

| Path | What |
|---|---|
| `edit_code/` | Paper A code (folder name kept from the joint repo; `./run_rsi.sh --paper A`) |
| `eval/rsicore/` | shared runtime, same as on branch `edit` |
| `data/`, `simple_data/` | datasets and splits |
| `plan/` | plans, run configs (`plan/configs/A_*`, `plan/configs/run/A_*`), pre-registration (`plan/prereg/`) |
| `plan/research/rsi-model-edit/`, `plan/research/self-quantization/` | Paper A research notes and novelty checks |

Branch `quota` holds Paper A only. Paper B (Recursive Self-Edit, `lora_code/`) is on branch `edit`, checked out in `../RSIModelEdit`. Branch `main` keeps the joint history up to the split (a8a1b88).
