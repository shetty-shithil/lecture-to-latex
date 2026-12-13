# Test run, 200 photos (code cfb8c07, preprocessing frozen)

| Model | Error (NED, lower is better) | Exact match |
|---|---|---|
| finetune_50k_tilt_20ep | 0.088 | 130/200 = 65.0% |
| qwen_original | 0.106 | 136/200 = 68.0% (as written, before the rewrite rules: error 0.333, exact 4/200) |
| finetune_50k_tilt | 0.128 | 105/200 = 52.5% |
| qwen_cleaned | 0.134 | 131/200 = 65.5% (as written, before the rewrite rules: error 0.362, exact 5/200) |
| finetune_50k | 0.153 | 98/200 = 49.0% |
| finetune_tilt | 0.187 | 84/200 = 42.0% |
| finetune_20ep | 0.199 | 79/200 = 39.5% |
| finetune_10ep | 0.247 | 66/200 = 33.0% |
| scratch_seed1 | 0.289 | 60/200 = 30.0% |
| scratch | 0.308 | 46/200 = 23.0% |
| ablation_small_encoder | 0.321 | 39/200 = 19.5% |
| no_2d_pos | 0.322 | 38/200 = 19.0% |
| synthetic | 0.449 | 17/200 = 8.5% |
| ablation_one_decoder_layer | 0.501 | 10/200 = 5.0% |
