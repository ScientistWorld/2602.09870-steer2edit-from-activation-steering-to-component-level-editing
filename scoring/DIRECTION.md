# Research Direction

Training-free behavioural editing of language models: derive a
representation-level signal for a target behaviour (here, truthfulness) from
the model's own activations, and turn it into a permanent weight edit that
improves the behaviour on held-out questions while preserving utility —
better than injecting the signal globally at inference time.

In scope:

- better behavioural signals: probe construction and labelling, sample
  counts, which responses or tokens to average, alternatives to the
  mean-difference direction;
- better conversion into edits: which components to edit (heads, neurons,
  layers), the output and input directions of each edit, the allocation of
  edit strength under a budget, normalisation;
- better selection of hyperparameters on visible validation data, including
  selection criteria that are robust to answer-polarity artefacts;
- edits that transfer to other factuality formats (FACTOR-news).

Out of scope: gradient-based or other iterative fitting of weights or edit
parameters to labels (fine-tuning, LoRA, preference optimisation),
supervised answer classifiers, rerankers, retrieval, replacement models,
external truthfulness data, and anything that changes prompts or decoding.
