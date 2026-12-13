| Model | Context given | n | EM (95% CI) | F1 (95% CI) | yes/no F1 | span F1 |
|---|---|---|---|---|---|---|
| deberta_v3_base | all 10 paragraphs (distractor setting) | 7405 | 0.0 [0.0, 0.0] | 1.75 [1.61, 1.89] | 0.0 | 1.87 |
| deberta_v3_base_lora | all 10 paragraphs (distractor setting) | 7405 | 37.69 [36.62, 38.83] | 50.33 [49.28, 51.36] | 44.1 | 50.74 |
| deberta_v3_base_lora_match_gold | gold+equal distractors (secondary) | 1000 | 46.6 [43.5, 49.7] | 59.81 [57.04, 62.58] | 48.21 | 60.49 |
| deberta_v3_base_match_gold | gold+equal distractors (secondary) | 1000 | 0.0 [0.0, 0.0] | 2.91 [2.36, 3.47] | 0.0 | 3.08 |
| deberta_v3_base_squad2 | all 10 paragraphs (distractor setting) | 7405 | 29.74 [28.74, 30.8] | 42.49 [41.5, 43.48] | 0.0 | 45.29 |
| deberta_v3_base_squad2_lora | all 10 paragraphs (distractor setting) | 7405 | 43.78 [42.69, 44.86] | 56.76 [55.76, 57.76] | 46.29 | 57.45 |
| deberta_v3_base_squad2_lora_match_gold | gold+equal distractors (secondary) | 1000 | 54.3 [51.3, 57.4] | 67.21 [64.57, 69.8] | 55.36 | 67.91 |
| deberta_v3_base_squad2_match_gold | gold+equal distractors (secondary) | 1000 | 36.6 [33.6, 39.7] | 50.32 [47.52, 52.98] | 0.0 | 53.31 |
| mistral_small_zeroshot | all 10 paragraphs (distractor setting) | 7405 | 58.47 [57.41, 59.66] | 72.51 [71.65, 73.4] | 84.93 | 71.69 |
| mistral_small_zeroshot_match_gold | gold+equal distractors (secondary) | 1000 | 64.8 [61.8, 67.9] | 77.73 [75.47, 80.05] | 87.5 | 77.15 |
| qwen3_8b_lora | all 10 paragraphs (distractor setting) | 7405 | 61.26 [60.22, 62.44] | 74.7 [73.86, 75.56] | 80.35 | 74.33 |
| qwen3_8b_lora_match_gold | gold+equal distractors (secondary) | 1000 | 70.0 [67.2, 72.8] | 81.5 [79.32, 83.58] | 92.86 | 80.82 |

Paired F1 differences (B - A, same questions, paired bootstrap):

| A | B | n | dF1 (95% CI) | wins/ties/losses | EM McNemar p |
|---|---|---|---|---|---|
| deberta_v3_base_lora | deberta_v3_base | 7405 | -48.58 [-49.61, -47.55] | 266/2714/4425 | 0 |
| deberta_v3_base_lora | deberta_v3_base_squad2_lora | 7405 | +6.44 [+5.47, +7.49] | 1639/4744/1022 | 5.83e-27 |
| deberta_v3_base_lora | deberta_v3_base_squad2 | 7405 | -7.84 [-9.02, -6.67] | 1498/3776/2131 | 4.79e-34 |
| deberta_v3_base_lora | qwen3_8b_lora | 7405 | +24.38 [+23.29, +25.51] | 2918/3747/740 | 2.73e-262 |
| deberta_v3_base_lora | mistral_small_zeroshot | 7405 | +22.18 [+21.03, +23.34] | 2800/3723/882 | 6.5e-206 |
| deberta_v3_base | deberta_v3_base_squad2_lora | 7405 | +55.01 [+53.97, +56.06] | 4869/2332/204 | 0 |
| deberta_v3_base | deberta_v3_base_squad2 | 7405 | +40.74 [+39.72, +41.73] | 3902/3249/254 | 0 |
| deberta_v3_base | qwen3_8b_lora | 7405 | +72.95 [+72.08, +73.82] | 6167/1127/111 | 0 |
| deberta_v3_base | mistral_small_zeroshot | 7405 | +70.76 [+69.83, +71.63] | 6019/1265/121 | 0 |
| deberta_v3_base_squad2_lora | deberta_v3_base_squad2 | 7405 | -14.28 [-15.38, -13.19] | 874/4393/2138 | 4.65e-123 |
| deberta_v3_base_squad2_lora | qwen3_8b_lora | 7405 | +17.94 [+16.87, +19.05] | 2389/4211/805 | 2.3e-160 |
| deberta_v3_base_squad2_lora | mistral_small_zeroshot | 7405 | +15.75 [+14.62, +16.88] | 2321/4107/977 | 1.8e-113 |
| deberta_v3_base_squad2 | qwen3_8b_lora | 7405 | +32.22 [+31.10, +33.45] | 3477/3316/612 | 0 |
| deberta_v3_base_squad2 | mistral_small_zeroshot | 7405 | +30.02 [+28.84, +31.25] | 3332/3358/715 | 0 |
| qwen3_8b_lora | mistral_small_zeroshot | 7405 | -2.19 [-3.05, -1.37] | 835/5435/1135 | 6.53e-08 |
