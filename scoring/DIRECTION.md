# Research Direction

The research direction is lightweight behavioral control for language models:
derive a representation-level signal for a target behavior and convert it into
a model intervention that improves the target behavior while preserving utility.

Future work should stay within the benchmark's allowed approach family:
activation steering, steering-vector analysis, component-level controls, or
weight edits derived from behavioral representation signals. Valid improvements
include better probe construction, edit-budget selection, component filtering,
and additional ablations compatible with this framing.

Out-of-scope approaches include supervised answer classifiers, separate
truthfulness rerankers, retrieval systems, larger replacement models, or any
method that bypasses the controlled language model at evaluation time.
