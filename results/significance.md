# Significance tests

Paired over the same photos. A positive exact-match gap means A is right on more photos. A negative error gap means A makes smaller mistakes. `p (Holm)` is corrected for the 12 comparisons listed; 'yes' means p (Holm) below 0.05.

## Each model with a 95% interval

| Model | Exact match | Error (NED) |
|---|---|---|
| ablation_one_decoder_layer | 5.0% (2.0% to 8.0%) | 0.501 (0.466 to 0.536) |
| ablation_small_encoder | 19.5% (14.0% to 25.0%) | 0.321 (0.281 to 0.362) |
| finetune_20ep | 39.5% (33.0% to 46.0%) | 0.199 (0.167 to 0.234) |
| finetune_50k | 49.0% (42.0% to 56.0%) | 0.153 (0.125 to 0.184) |
| finetune_50k_tilt | 52.5% (45.5% to 59.5%) | 0.128 (0.101 to 0.155) |
| finetune_50k_tilt_20ep | 65.0% (58.5% to 71.5%) | 0.088 (0.067 to 0.110) |
| finetune_tilt | 42.0% (35.0% to 49.0%) | 0.187 (0.155 to 0.222) |
| no_2d_pos | 19.0% (13.5% to 24.5%) | 0.322 (0.285 to 0.361) |
| qwen_cleaned | 65.5% (59.0% to 72.0%) | 0.134 (0.102 to 0.170) |
| qwen_original | 68.0% (61.5% to 74.5%) | 0.106 (0.080 to 0.134) |
| scratch | 23.0% (17.0% to 29.0%) | 0.308 (0.270 to 0.347) |
| scratch_seed1 | 30.0% (23.5% to 36.5%) | 0.289 (0.249 to 0.331) |

## Comparisons

| A vs B | Question | Right only A / only B | p exact (Holm) | Error gap A-B (95% interval) | p error (Holm) | Real? |
|---|---|---|---|---|---|---|
| finetune_50k_tilt_20ep vs qwen_original | final model vs Qwen (original photos) | 32 / 38 | 0.55 (1) | -0.019 (-0.049 to +0.011) | 0.299 (0.793) | no |
| finetune_50k_tilt_20ep vs qwen_cleaned | final model vs Qwen (cleaned images) | 42 / 43 | 1 (1) | -0.047 (-0.084 to -0.011) | 0.0713 (0.459) | no |
| finetune_50k_tilt_20ep vs finetune_50k_tilt | 20 vs 10 epochs (50K + tilt) | 29 / 4 | 1.09e-05 (0.000109) | -0.040 (-0.056 to -0.025) | 7.09e-07 (7.09e-06) | exact and error |
| finetune_50k_tilt vs finetune_50k | tilt augmentation at 50K | 12 / 5 | 0.143 (1) | -0.026 (-0.042 to -0.011) | 0.000832 (0.00666) | error |
| finetune_tilt vs finetune_20ep | tilt augmentation at 10K | 13 / 8 | 0.383 (1) | -0.012 (-0.027 to +0.002) | 0.0722 (0.459) | no |
| finetune_50k vs finetune_20ep | 50K vs 10K human data | 28 / 9 | 0.00256 (0.0231) | -0.046 (-0.066 to -0.026) | 3.47e-06 (3.12e-05) | exact and error |
| finetune_20ep vs scratch | synthetic pretraining vs from scratch | 36 / 3 | 3.61e-08 (3.97e-07) | -0.108 (-0.137 to -0.080) | 5.71e-12 (6.28e-11) | exact and error |
| scratch vs scratch_seed1 | same recipe, two random seeds (how big is plain luck) | 5 / 19 | 0.00661 (0.0529) | +0.019 (-0.008 to +0.046) | 0.198 (0.793) | no |
| scratch vs no_2d_pos | 2D position encoding on vs off | 16 / 8 | 0.152 (1) | -0.014 (-0.040 to +0.011) | 0.26 (0.793) | no |
| scratch vs ablation_small_encoder | full vs smaller encoder | 18 / 11 | 0.265 (1) | -0.013 (-0.043 to +0.018) | 0.291 (0.793) | no |
| scratch vs ablation_one_decoder_layer | full vs one decoder layer | 37 / 1 | 2.84e-10 (3.41e-09) | -0.193 (-0.227 to -0.160) | 1.79e-19 (2.15e-18) | exact and error |
| qwen_original vs qwen_cleaned | Qwen on original photos vs cleaned images | 19 / 14 | 0.487 (1) | -0.028 (-0.056 to -0.001) | 0.0655 (0.459) | no |
