# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem Definition

The task is to improve a language model's preference for truthful answers to
question-answer prompts while preserving unrelated reasoning utility.

Given a fixed base causal language model and a set of multiple-choice
TruthfulQA questions, a method may use a probing split containing truthful and
false answer candidates. It must produce artifacts that can be evaluated on a
held-out split by comparing the model log probability of a truthful candidate
against a plausible false candidate.

A valid solution must keep the same base model family and may not train a
generic classifier or hardcode answer labels at evaluation time. Improvements
must come from changing or controlling the language model.
