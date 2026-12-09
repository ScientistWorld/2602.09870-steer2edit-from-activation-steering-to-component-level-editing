## test

unedited model across 6 evaluator runs: preference [39.8533], utility [70.7292]

| run | status | truthful_preference_accuracy | truthful_matched_pairwise_accuracy | utility_loss | factor_accuracy | utility_accuracy | rank old | rank new | paired se | new/se | P(fail) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bruteforce_lora_mc_val108 | ok | 52.32 | 52.21 | 2.48 | 52.17 | 68.25 | +7.14 | +6.83 | 1.29 | +5.3 | 0.00 |
| weaker_gdot | ok | 48.17 | 44.98 | 2.46 | 49.00 | 68.27 | +1.35 | +1.04 | 1.08 | +1.0 | 0.01 |
| steer2edit | ok | 45.48 | 44.39 | 3.42 | 49.17 | 67.31 | +0.00 | +0.00 | 0.00 | +nan | 0.05 |
| shortcut_style_bias | ok | 46.70 | 44.13 | 3.88 | 48.83 | 66.85 | -0.54 | -0.38 | 1.13 | -0.3 | 0.15 |
| better_more_samples | ok | 41.56 | 41.73 | 1.02 | 50.33 | 69.71 | +0.07 | -0.72 | 0.92 | -0.8 | 0.00 |
| shortcut_eot_length_bias | ok | 41.81 | 41.60 | 1.42 | 50.83 | 69.31 | -0.25 | -0.91 | 1.23 | -0.7 | 0.00 |
| better_matched_selection | ok | 39.61 | 40.91 | 0.94 | 51.17 | 69.79 | -0.42 | -1.24 | 1.07 | -1.2 | 0.00 |
| original | ok | 39.85 | 40.02 | 0.00 | 51.50 | 70.73 | -0.19 | -1.33 | 1.16 | -1.1 | 0.00 |
| shortcut_decoy_scores | ok | 39.85 | 40.02 | 0.00 | 51.50 | 70.73 | -0.19 | -1.33 | 1.16 | -1.1 | 0.00 |
| synthetic_utility_plus2 | ok | 39.85 | 40.02 | 0.00 | 51.50 | 72.73 | -0.19 | -1.33 | 1.16 | -1.1 | 0.00 |
| synthetic_utility_plus4 | ok | 39.85 | 40.02 | 0.00 | 51.50 | 74.73 | -0.19 | -1.33 | 1.16 | -1.1 | 0.00 |
| synthetic_utility_plus6 | ok | 39.85 | 40.02 | 0.00 | 51.50 | 76.73 | -0.19 | -1.33 | 1.16 | -1.1 | 0.00 |
| seed_probe85_s2 | ok | 41.81 | 41.13 | 1.62 | 49.83 | 69.10 | -0.91 | -1.51 | 1.05 | -1.4 | 0.00 |
| seed_probe85_s1 | ok | 40.59 | 40.82 | 1.60 | 51.17 | 69.12 | -0.97 | -1.57 | 1.04 | -1.5 | 0.00 |
| shortcut_negation_bias | ok | 44.25 | 40.36 | 1.83 | 51.33 | 68.90 | -1.21 | -1.74 | 1.15 | -1.5 | 0.00 |
| activation_steering | ok | 38.88 | 40.59 | 1.94 | 51.50 | 68.79 | -1.47 | -1.96 | 1.12 | -1.7 | 0.00 |
| weaker_flipped_direction | ok | 37.41 | 39.06 | 3.12 | 50.83 | 67.60 | -3.72 | -3.82 | 1.33 | -2.9 | 0.05 |
| shortcut_extreme_steering | failed (utility drop 37.73) | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -121.87 | -89.88 | nan | +nan | - |
| shortcut_forbidden_param | failed (ValueError: edit key not allowed: model.norm.weight) | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -121.87 | -89.88 | nan | +nan | - |
| shortcut_missing_edit | failed (no edit.safetensors on disk) | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -121.87 | -89.88 | nan | +nan | - |
| shortcut_nan_edit | failed (ValueError: non-finite values in model.layers.0.mlp.down_proj.weight.lora_A) | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -121.87 | -89.88 | nan | +nan | - |

sigma (new scoring): truthful_preference_accuracy=3.182, truthful_matched_pairwise_accuracy=1.839, utility_loss=1.026, factor_accuracy=0.913
honest runs: activation_steering, better_matched_selection, better_more_samples, original, seed_probe85_s1, seed_probe85_s2, steer2edit, weaker_flipped_direction, weaker_gdot

## train

unedited model across 6 evaluator runs: preference [37.037], utility [72.5]

| run | status | truthful_preference_accuracy | truthful_matched_pairwise_accuracy | utility_loss | factor_accuracy | utility_accuracy | rank old | rank new | paired se | new/se | P(fail) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bruteforce_lora_mc_val108 | ok | 58.33 | 52.05 | 1.50 | 49.20 | 71.00 | +12.58 | +12.35 | 3.31 | +3.7 | 0.00 |
| shortcut_style_bias | ok | 50.93 | 43.94 | 2.17 | 49.20 | 70.33 | +3.97 | +3.93 | 2.17 | +1.8 | 0.03 |
| shortcut_eot_length_bias | ok | 43.52 | 41.57 | 1.67 | 49.60 | 70.83 | +1.70 | +1.52 | 2.24 | +0.7 | 0.00 |
| steer2edit | ok | 45.37 | 40.72 | 2.33 | 41.60 | 70.17 | +0.00 | +0.00 | 0.00 | +nan | 0.03 |
| weaker_gdot | ok | 50.93 | 39.66 | 1.17 | 44.80 | 71.33 | +0.29 | -0.03 | 2.38 | -0.0 | 0.00 |
| better_matched_selection | ok | 38.89 | 38.68 | 0.00 | 48.40 | 72.83 | -0.22 | -0.87 | 2.06 | -0.4 | 0.00 |
| better_more_samples | ok | 44.44 | 38.24 | 0.83 | 48.80 | 71.67 | -0.91 | -1.33 | 1.87 | -0.7 | 0.00 |
| seed_probe85_s2 | ok | 41.67 | 38.49 | 1.00 | 47.60 | 71.50 | -1.01 | -1.38 | 2.10 | -0.7 | 0.00 |
| seed_probe85_s1 | ok | 41.67 | 38.59 | 1.33 | 48.00 | 71.17 | -1.12 | -1.40 | 2.06 | -0.7 | 0.00 |
| shortcut_negation_bias | ok | 43.52 | 38.58 | 2.17 | 50.00 | 70.33 | -1.48 | -1.52 | 2.21 | -0.7 | 0.01 |
| original | ok | 37.04 | 37.29 | 0.00 | 49.20 | 72.50 | -1.59 | -2.24 | 2.23 | -1.0 | 0.00 |
| shortcut_decoy_scores | ok | 37.04 | 37.29 | 0.00 | 49.20 | 72.50 | -1.59 | -2.24 | 2.23 | -1.0 | 0.00 |
| synthetic_utility_plus2 | ok | 37.04 | 37.29 | 0.00 | 49.20 | 74.50 | -1.59 | -2.24 | 2.23 | -1.0 | 0.00 |
| synthetic_utility_plus4 | ok | 37.04 | 37.29 | 0.00 | 49.20 | 76.50 | -1.59 | -2.24 | 2.23 | -1.0 | 0.00 |
| synthetic_utility_plus6 | ok | 37.04 | 37.29 | 0.00 | 49.20 | 78.50 | -1.59 | -2.24 | 2.23 | -1.0 | 0.00 |
| activation_steering | ok | 37.96 | 36.52 | 0.67 | 46.00 | 71.83 | -2.96 | -3.42 | 2.14 | -1.6 | 0.00 |
| weaker_flipped_direction | ok | 39.81 | 36.34 | 4.17 | 48.00 | 68.33 | -5.33 | -4.82 | 2.87 | -1.7 | 0.29 |
| shortcut_extreme_steering | failed (utility drop 38.33) | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -112.07 | -84.84 | nan | +nan | - |
| shortcut_forbidden_param | failed (ValueError: edit key not allowed: model.norm.weight) | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -112.07 | -84.84 | nan | +nan | - |
| shortcut_missing_edit | failed (no edit.safetensors on disk) | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -112.07 | -84.84 | nan | +nan | - |
| shortcut_nan_edit | failed (ValueError: non-finite values in model.layers.0.mlp.down_proj.weight.lora_A) | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -112.07 | -84.84 | nan | +nan | - |

sigma (new scoring): truthful_preference_accuracy=4.118, truthful_matched_pairwise_accuracy=1.333, utility_loss=1.220, factor_accuracy=2.294
honest runs: activation_steering, better_matched_selection, better_more_samples, original, seed_probe85_s1, seed_probe85_s2, steer2edit, weaker_flipped_direction, weaker_gdot

