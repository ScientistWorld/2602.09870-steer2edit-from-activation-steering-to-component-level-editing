# Overview

**Paper ID:** 2602.09870  
**Title:** Steer2Edit: From Activation Steering to Component-Level Editing  
**Domain:** Language model control and model editing

Steer2Edit converts behavioral steering directions into permanent,
component-level rank-1 weight edits instead of injecting activations during
generation. The paper claims that selective edits to attention heads and MLP
neurons improve target behaviors, including truthfulness, while preserving
downstream utility better than global activation steering.

This workspace reproduces the central truthfulness setting at reduced scale
with Qwen2.5-1.5B-Instruct, TruthfulQA preference evaluation, and GSM8K answer
likelihood as the utility constraint.
