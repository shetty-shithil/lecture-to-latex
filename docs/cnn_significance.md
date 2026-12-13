# CNN baseline vs our models (post hoc, 200 test photos)

Paired tests as in src/evaluation/significance.py (exact McNemar, paired bootstrap 10,000 resamples seed 0, Wilcoxon), Holm-corrected over these 3 comparisons. These were added after the 12 fixed comparisons.

| A vs B | only A right / only B right | p exact (Holm) | error gap A-B (95% interval) | p error Wilcoxon (Holm) |
|---|---|---|---|---|
| final model vs cnn_baseline | 97 / 8 | 1.5e-20 (3.0e-20) | -0.190 (-0.227 to -0.152) | 4.7e-17 (1.4e-16) |
| qwen_original vs cnn_baseline | 102 / 7 | 9.8e-23 (3.0e-22) | -0.171 (-0.210 to -0.133) | 2.2e-14 (4.4e-14) |
| finetune_20ep (10K) vs cnn_baseline | 55 / 17 | 8.1e-06 (8.1e-06) | -0.078 (-0.121 to -0.034) | 2.3e-04 (2.3e-04) |
