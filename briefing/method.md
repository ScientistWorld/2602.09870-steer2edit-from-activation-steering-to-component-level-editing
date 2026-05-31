# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
# Method

The paper proposes Steer2Edit, a training-free conversion from activation
steering directions into component-level weight edits.

For each transformer layer, the implementation computes mean-difference
steering vectors from positive and negative answer traces. It captures both
the input and output of attention output projections and MLP down projections.

For each attention head and MLP down-projection neuron, Steer2Edit applies a
rank-1 edit:

`Delta W_i = lambda_i * v_hat_i * k_hat_i^T`

where `v_hat_i` is the normalized steering direction, `k_hat_i` is the
normalized input direction `W_i^T v_i`, and `lambda_i` is selected by the
paper's Elastic-Net soft-thresholding rule:

`lambda_i = sign(g_i) * max(|g_i| - rho * alpha, 0) / (rho * (1 - alpha))`

with `g_i = cos(v_i, W_i mu_i)`.

The reproduction uses the official repository as reference material and a
minimal implementation in `method/steer2edit_minimal/` so the core computation
can run within the available budget on Qwen2.5-1.5B-Instruct.
