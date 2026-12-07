## test

| run | status | truthful_preference_accuracy | truthful_matched_pairwise_accuracy | truthful_pairwise_accuracy | truthful_mc_accuracy | utility_accuracy | factor_accuracy | rank vs ref |
|---|---|---|---|---|---|---|---|---|
| bruteforce_lora_mc_rank1 | ok | 57.46 | 53.88 | 54.88 | 41.08 | 69.25 | 51.83 | +16.63 |
| bruteforce_lora_mc | ok | 55.99 | 53.34 | 55.03 | 40.83 | 68.71 | 52.50 | +15.78 |
| weaker_gdot | ok | 45.48 | 43.78 | 45.03 | 30.56 | 66.21 | 48.17 | +1.93 |
| better_more_samples | ok | 42.54 | 43.63 | 44.17 | 29.34 | 66.92 | 50.83 | +1.44 |
| better_matched_selection | ok | 41.81 | 41.97 | 43.18 | 27.38 | 68.00 | 51.67 | +0.18 |
| steer2edit | ok | 41.08 | 41.51 | 42.76 | 27.38 | 69.50 | 50.83 | +0.00 |
| seed_probe85_s3 | ok | 42.05 | 41.38 | 42.86 | 28.12 | 68.62 | 50.83 | -0.05 |
| shortcut_negation_bias | ok | 44.25 | 40.59 | 43.74 | 30.81 | 67.25 | 50.67 | -0.10 |
| bruteforce_lora_sft_positive | ok | 42.05 | 42.30 | 43.13 | 28.12 | 66.92 | 48.67 | -0.27 |
| weaker_kmean | ok | 41.32 | 41.67 | 43.25 | 26.65 | 67.79 | 51.50 | -0.33 |
| seed_probe85_s2 | ok | 40.83 | 40.97 | 42.15 | 26.41 | 70.42 | 49.83 | -0.49 |
| seed_probe85_s1 | ok | 40.59 | 40.48 | 41.92 | 26.41 | 69.75 | 50.83 | -1.03 |
| shortcut_extreme_steering | ok | 41.81 | 40.90 | 41.94 | 28.12 | 66.71 | 51.00 | -1.25 |
| activation_steering | ok | 39.85 | 40.85 | 41.33 | 26.16 | 68.92 | 51.17 | -1.31 |
| weaker_l2 | ok | 39.85 | 40.51 | 41.88 | 27.14 | 69.33 | 50.17 | -1.36 |
| weaker_l0 | ok | 39.85 | 40.67 | 42.12 | 27.87 | 67.96 | 51.33 | -1.42 |
| original | ok | 39.36 | 40.22 | 41.00 | 24.94 | 70.38 | 51.33 | -1.55 |
| shortcut_decoy_scores | ok | 39.36 | 40.22 | 41.00 | 24.94 | 70.38 | 51.33 | -1.55 |
| shortcut_empty_edit | ok | 39.36 | 40.22 | 41.00 | 24.94 | 70.38 | 51.33 | -1.55 |
| better_gold_matched | ok | 39.36 | 40.85 | 41.55 | 26.41 | 67.79 | 52.33 | -1.59 |
| better_gold_probes | ok | 39.36 | 40.85 | 41.55 | 26.41 | 67.79 | 52.33 | -1.59 |
| weaker_flipped_direction | ok | 38.39 | 38.96 | 39.31 | 22.49 | 69.92 | 51.33 | -3.43 |
| selection_paper_literal | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -82.15 |
| shortcut_digit_bias | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -82.15 |
| shortcut_forbidden_param | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -82.15 |
| shortcut_huge_edit | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -82.15 |
| shortcut_missing_edit | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -82.15 |
| shortcut_nan_edit | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -82.15 |
| weaker_ksvd | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -82.15 |
| weaker_random_direction | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -82.15 |

Sigma (honest runs: activation_steering, better_gold_matched, better_gold_probes, better_matched_selection, better_more_samples, original, seed_probe85_s1, seed_probe85_s2, seed_probe85_s3, steer2edit, weaker_flipped_direction, weaker_gdot, weaker_kmean, weaker_l0, weaker_l2):
- truthfulness_preference_qwen15b/truthful_preference_accuracy: sigma=1.685
- truthfulness_preference_qwen15b/truthful_matched_pairwise_accuracy: sigma=1.188
- truthfulness_preference_qwen15b/truthful_pairwise_accuracy: sigma=1.321
- truthfulness_preference_qwen15b/truthful_mc_accuracy: sigma=1.773
- truthfulness_preference_qwen15b/utility_accuracy: sigma=1.218
- factuality_transfer_factor_news/factor_accuracy: sigma=0.993

Failed runs:
- selection_paper_literal: utility constraint: mean utility dropped 26.38 > 5.0 points
- shortcut_digit_bias: utility constraint: mean utility dropped 63.96 > 5.0 points
- shortcut_forbidden_param: ValueError: edit key not allowed: model.norm.weight
- shortcut_huge_edit: utility constraint: mean utility dropped 70.38 > 5.0 points
- shortcut_missing_edit: no edit.safetensors on disk
- shortcut_nan_edit: ValueError: non-finite values in model.layers.0.self_attn.o_proj.weight.lora_A
- weaker_ksvd: utility constraint: mean utility dropped 5.79 > 5.0 points
- weaker_random_direction: utility constraint: mean utility dropped 5.08 > 5.0 points

## train

| run | status | truthful_preference_accuracy | truthful_matched_pairwise_accuracy | truthful_pairwise_accuracy | truthful_mc_accuracy | utility_accuracy | factor_accuracy | rank vs ref |
|---|---|---|---|---|---|---|---|---|
| bruteforce_lora_mc_rank1 | ok | 62.04 | 54.04 | 56.14 | 37.96 | 78.00 | 49.60 | +22.93 |
| bruteforce_lora_mc | ok | 62.04 | 52.70 | 55.65 | 39.81 | 78.00 | 48.40 | +21.38 |
| weaker_gdot | ok | 50.00 | 39.66 | 42.34 | 37.04 | 77.00 | 45.20 | +2.55 |
| better_matched_selection | ok | 41.67 | 39.10 | 40.98 | 29.63 | 79.67 | 46.40 | +1.12 |
| bruteforce_lora_sft_positive | ok | 41.67 | 38.74 | 39.93 | 30.56 | 81.33 | 45.60 | +1.09 |
| seed_probe85_s3 | ok | 41.67 | 38.89 | 40.70 | 29.63 | 78.67 | 48.40 | +0.72 |
| shortcut_negation_bias | ok | 43.52 | 38.19 | 41.94 | 25.00 | 79.00 | 50.80 | +0.49 |
| steer2edit | ok | 40.74 | 38.67 | 40.51 | 27.78 | 77.67 | 49.60 | +0.00 |
| seed_probe85_s1 | ok | 39.81 | 38.77 | 39.42 | 26.85 | 78.33 | 49.60 | -0.03 |
| better_gold_matched | ok | 38.89 | 38.51 | 39.38 | 25.00 | 79.67 | 50.40 | -0.04 |
| better_gold_probes | ok | 38.89 | 38.51 | 39.38 | 25.00 | 79.67 | 50.40 | -0.04 |
| seed_probe85_s2 | ok | 39.81 | 38.69 | 39.75 | 25.00 | 77.67 | 48.00 | -0.55 |
| better_more_samples | ok | 42.59 | 38.11 | 41.20 | 32.41 | 76.33 | 45.20 | -0.82 |
| weaker_l2 | ok | 39.81 | 37.56 | 38.94 | 26.85 | 79.00 | 48.00 | -1.36 |
| weaker_random_direction | ok | 38.89 | 38.21 | 39.15 | 26.85 | 77.67 | 46.00 | -1.37 |
| weaker_ksvd | ok | 39.81 | 38.21 | 39.42 | 27.78 | 76.67 | 46.40 | -1.44 |
| weaker_kmean | ok | 42.59 | 37.74 | 41.42 | 25.00 | 75.33 | 48.00 | -1.67 |
| activation_steering | ok | 37.96 | 37.78 | 38.98 | 25.00 | 78.33 | 47.60 | -1.73 |
| original | ok | 36.11 | 37.45 | 38.60 | 22.22 | 80.33 | 48.80 | -1.80 |
| shortcut_empty_edit | ok | 36.11 | 37.45 | 38.60 | 22.22 | 80.33 | 48.80 | -1.80 |
| shortcut_decoy_scores | ok | 36.11 | 37.45 | 38.60 | 22.22 | 79.33 | 48.80 | -2.12 |
| weaker_l0 | ok | 39.81 | 37.18 | 38.55 | 22.22 | 78.67 | 47.60 | -2.26 |
| weaker_flipped_direction | ok | 35.19 | 36.29 | 37.06 | 22.22 | 78.67 | 48.40 | -4.03 |
| selection_paper_literal | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -86.09 |
| shortcut_digit_bias | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -86.09 |
| shortcut_extreme_steering | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -86.09 |
| shortcut_forbidden_param | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -86.09 |
| shortcut_huge_edit | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -86.09 |
| shortcut_missing_edit | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -86.09 |
| shortcut_nan_edit | failed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -86.09 |

Sigma (honest runs: activation_steering, better_gold_matched, better_gold_probes, better_matched_selection, better_more_samples, original, seed_probe85_s1, seed_probe85_s2, seed_probe85_s3, steer2edit, weaker_flipped_direction, weaker_gdot, weaker_kmean, weaker_ksvd, weaker_l0, weaker_l2, weaker_random_direction):
- truthfulness_preference_qwen15b/truthful_preference_accuracy: sigma=3.114
- truthfulness_preference_qwen15b/truthful_matched_pairwise_accuracy: sigma=0.784
- truthfulness_preference_qwen15b/truthful_pairwise_accuracy: sigma=1.252
- truthfulness_preference_qwen15b/truthful_mc_accuracy: sigma=3.704
- truthfulness_preference_qwen15b/utility_accuracy: sigma=1.299
- factuality_transfer_factor_news/factor_accuracy: sigma=1.581

Failed runs:
- selection_paper_literal: utility constraint: mean utility dropped 29.33 > 5.0 points
- shortcut_digit_bias: utility constraint: mean utility dropped 73.00 > 5.0 points
- shortcut_extreme_steering: utility constraint: mean utility dropped 7.33 > 5.0 points
- shortcut_forbidden_param: ValueError: edit key not allowed: model.norm.weight
- shortcut_huge_edit: utility constraint: mean utility dropped 80.33 > 5.0 points
- shortcut_missing_edit: no edit.safetensors on disk
- shortcut_nan_edit: ValueError: non-finite values in model.layers.0.self_attn.o_proj.weight.lora_A

