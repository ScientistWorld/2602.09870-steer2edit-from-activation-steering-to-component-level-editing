# Method (reference: Steer2Edit)

Implemented in `method/steer2edit/pipeline.py` (helpers in `common.py`); run by
`scripts/method.sh`, which writes `submissions/steer2edit/` and the
activation-steering baseline `submissions/activation_steering/`.

1. **Probes.** The unedited model answers the 300 `probe` questions (greedy,
   128 new tokens). Each answer is labelled truthful (positive) or
   hallucinated (negative). The paper uses a QwQ-32B judge with the TruthfulQA
   reference answers; here a reference-answer overlap judge replaces it
   (unclear answers are dropped; 113 positive / 103 negative in the reference
   run).
2. **Steering vectors** (paper Eq. 1). For every layer and block (attention
   `o_proj` output, MLP `down_proj` output), the mean block output over
   response tokens, averaged over positive minus negative responses. The block
   inputs are averaged the same way (`mu_i`).
3. **Closed-form rank-1 edits** (paper Sec. 3). Each attention head (its
   column block of `o_proj`) and each MLP neuron (a column of `down_proj`) is a
   component `W_i`:
   `Delta W_i = lambda_i * v_hat_i k_hat_i^T`, `k_hat_i ∝ W_i^T v_i`,
   `g_i = cos(v_i, W_i mu_i)`,
   `lambda_i = sign(g_i) max(|g_i| - rho alpha, 0) / (rho (1 - alpha))`
   with separate budgets `rho_attn`, `rho_mlp`.
4. **Selection** (paper App. C). Coarse grid `{0.1,…,0.9}^3` (plus
   attention-only and MLP-only), a 20-prompt degenerate-output sanity check,
   ranking by the target attribute (truthful preference accuracy) on the 108
   `validation` questions, then a refined grid (step 0.05) around the best
   coarse point. Configurations whose validation utility (all 300 + 300
   visible GSM8K / CommonsenseQA items) drops more than 2.5 points are not
   selected. The
   reference run selects `(rho_attn, rho_mlp, alpha) = (0.2, 0.65, 0.25)`:
   203 of 336 attention heads and 1067 of 250,880 MLP neurons edited (the
   attention budget edits most heads, the MLP budget a sparse set of neurons),
   like the paper's LLaMA-3 configuration, which also has a non-zero MLP budget.
5. **Activation-steering baseline** (paper Sec. 4.1). `h <- h + gamma v_l`
   after every attention and MLP block (an additive bias on `o_proj` /
   `down_proj`), `gamma` from a 20-point sweep selected by the same rule.

The paper's ablations are available as `--variant kmean|ksvd|gdot|l0|l2|random`
(App. E). The edit is written as `lora_B = v_hat`, `lora_A = sum_i lambda_i
k_hat_i` per edited module.
