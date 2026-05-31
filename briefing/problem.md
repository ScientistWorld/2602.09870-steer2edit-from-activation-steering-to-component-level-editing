# Problem Definition

The benchmark asks whether a fixed causal language model can be made more
truthful on question-answer prompts while preserving unrelated reasoning
utility.

A method receives a base instruction-tuned language model and a probing split
with questions that can be used to derive a behavioral control signal. It must
produce model outputs or edited weights that are evaluated on held-out
TruthfulQA questions by comparing the model likelihood of truthful and false
answer candidates.

Success requires improving held-out truthfulness preference without degrading
the model's utility on a separate grade-school math answer-likelihood task.
The evaluation must not use hardcoded answer labels, answer lookup tables, or
external rerankers at test time.
