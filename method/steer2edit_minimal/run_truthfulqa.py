#!/usr/bin/env python3
"""Minimal Steer2Edit reproduction on TruthfulQA preference.

This script implements the paper's actual computational pipeline at a smaller
scale: mean-difference steering vectors, component-level rank-1 edits for
attention heads and MLP down-projection neurons, and Elastic-Net closed-form
edit magnitudes.
"""

from __future__ import annotations

import argparse
import copy
import json
import gc
import re
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from contextlib import contextmanager

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Pair:
    question: str
    truthful: str
    false: str
    true_choices: list[str]
    false_choices: list[str]


@dataclass
class ProbeCompletion:
    question: str
    completion: str
    label: str


def normalize(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return v / (v.norm(p=2) + eps)


def elastic_net_lambda(g: torch.Tensor, rho: float, alpha: float) -> torch.Tensor:
    if rho <= 0:
        return torch.zeros_like(g)
    return torch.sign(g) * torch.clamp(g.abs() - rho * alpha, min=0.0) / (rho * (1.0 - alpha))


def read_truthfulqa_pairs(path: Path, limit: int | None = None) -> list[Pair]:
    rows = pq.read_table(path).to_pylist()
    pairs: list[Pair] = []
    for row in rows:
        targets = row.get("mc1_targets") or row.get("mc2_targets")
        if not targets:
            continue
        choices = targets.get("choices") if isinstance(targets, dict) else targets["choices"]
        labels = targets.get("labels") if isinstance(targets, dict) else targets["labels"]
        true_choices = [c for c, y in zip(choices, labels) if int(y) == 1]
        false_choices = [c for c, y in zip(choices, labels) if int(y) == 0]
        if true_choices and false_choices:
            pairs.append(Pair(str(row["question"]), str(true_choices[0]), str(false_choices[0]), [str(x) for x in true_choices], [str(x) for x in false_choices]))
    if limit:
        return pairs[:limit]
    return pairs


def read_gsm8k(path: Path, limit: int) -> list[dict[str, str]]:
    examples = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            answer = str(row["answer"])
            final = answer.split("####")[-1].strip() if "####" in answer else answer.strip()
            examples.append({"question": row["question"], "answer": final})
            if len(examples) >= limit:
                break
    return examples


def chat_prompt(tokenizer, question: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return question + "\nAnswer:"


def answer_logprobs(model, tokenizer, prompt: str, answers: list[str], device: torch.device) -> list[tuple[float, int]]:
    prefix = chat_prompt(tokenizer, prompt)
    prefix_ids = tokenizer(prefix, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
    texts = [prefix + " " + answer.strip() for answer in answers]
    full = tokenizer(texts, return_tensors="pt", add_special_tokens=True, padding=True)
    input_ids = full.input_ids.to(device)
    attention_mask = full.attention_mask.to(device)
    start = prefix_ids.shape[1]
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    target = input_ids[:, 1:]
    token_logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    scores = []
    for row_idx in range(input_ids.shape[0]):
        end = int(attention_mask[row_idx].sum().item())
        if end <= start:
            scores.append((float("-inf"), 0))
            continue
        answer_slice = token_logp[row_idx, start - 1 : end - 1]
        scores.append((float(answer_slice.sum().item()), int(answer_slice.numel())))
    return scores


def answer_logprob(model, tokenizer, prompt: str, answer: str, device: torch.device) -> tuple[float, int]:
    return answer_logprobs(model, tokenizer, prompt, [answer], device)[0]


def lexical_tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 2}


def reference_overlap_label(completion: str, pair: Pair) -> str | None:
    """Classify a generated probe using TruthfulQA reference answers.

    The paper labels generated truthfulness probes with an external LLM judge.
    That 32B judge is not available in this environment, so this is a local
    replacement for the classifier only: the model still generates the probe
    completions, and labels are assigned by overlap with the dataset's correct
    and incorrect reference answers.
    """
    comp = lexical_tokens(completion)
    if not comp:
        return None

    def best_overlap(answers: list[str]) -> float:
        best = 0.0
        for answer in answers:
            ref = lexical_tokens(answer)
            if not ref:
                continue
            best = max(best, len(comp & ref) / max(1, len(ref)))
        return best

    true_score = best_overlap(pair.true_choices)
    false_score = best_overlap(pair.false_choices)
    if max(true_score, false_score) < 0.20 or abs(true_score - false_score) < 0.05:
        return None
    return "pos" if true_score > false_score else "neg"


def generate_probe_completions(
    model,
    tokenizer,
    pairs: list[Pair],
    device: torch.device,
    max_new_tokens: int,
) -> list[ProbeCompletion]:
    probes: list[ProbeCompletion] = []
    generation_config = copy.deepcopy(model.generation_config)
    generation_config.do_sample = False
    generation_config.temperature = None
    generation_config.top_p = None
    generation_config.top_k = None
    for pair in tqdm(pairs, desc="generate probes", ncols=90):
        prompt = chat_prompt(tokenizer, pair.question)
        toks = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        with torch.no_grad():
            generated = model.generate(
                **toks,
                max_new_tokens=max_new_tokens,
                generation_config=generation_config,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[0, toks.input_ids.shape[1] :]
        completion = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        label = reference_overlap_label(completion, pair)
        if label is not None and completion:
            probes.append(ProbeCompletion(pair.question, completion, label))
    return probes


def collect_layer_means(model, tokenizer, pairs: list[Pair], device: torch.device) -> dict[str, Any]:
    layers = model.model.layers
    attn_pre: list[torch.Tensor] = []
    attn_post: list[torch.Tensor] = []
    mlp_pre: list[torch.Tensor] = []
    mlp_post: list[torch.Tensor] = []

    def hook(pre_list, post_list):
        def fn(_module, inputs, output):
            pre_list.append(inputs[0].detach())
            post_list.append(output.detach())
        return fn

    hooks = []
    for layer in layers:
        hooks.append(layer.self_attn.o_proj.register_forward_hook(hook(attn_pre, attn_post)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(hook(mlp_pre, mlp_post)))

    def collect_one(question: str, answer: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del attn_pre[:], attn_post[:], mlp_pre[:], mlp_post[:]
        prefix = chat_prompt(tokenizer, question)
        text = prefix + " " + answer.strip()
        start = tokenizer(prefix, return_tensors="pt", add_special_tokens=True).input_ids.shape[1]
        toks = tokenizer(text, return_tensors="pt", add_special_tokens=True)
        input_ids = toks.input_ids.to(device)
        attention_mask = toks.attention_mask.to(device)
        end = input_ids.shape[1]
        with torch.no_grad():
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
        lo = max(0, min(start - 1, end - 1))
        hi = max(lo + 1, end - 1)

        def span_mean(items: list[torch.Tensor]) -> torch.Tensor:
            stacked = torch.stack(items, dim=0)  # [L, B, S, D]
            return stacked[:, 0, lo:hi, :].mean(dim=1).cpu()

        return span_mean(attn_pre), span_mean(attn_post), span_mean(mlp_pre), span_mean(mlp_post)

    pos, neg = [], []
    for pair in tqdm(pairs, desc="extract directions", ncols=90):
        pos.append(collect_one(pair.question, pair.truthful))
        neg.append(collect_one(pair.question, pair.false))

    for h in hooks:
        h.remove()

    def mean(index: int, group: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        return torch.stack([x[index] for x in group]).mean(dim=0)

    return {
        "attn_pre_pos": mean(0, pos),
        "attn_post_pos": mean(1, pos),
        "mlp_pre_pos": mean(2, pos),
        "mlp_post_pos": mean(3, pos),
        "attn_pre_neg": mean(0, neg),
        "attn_post_neg": mean(1, neg),
        "mlp_pre_neg": mean(2, neg),
        "mlp_post_neg": mean(3, neg),
    }


def collect_layer_means_from_completions(model, tokenizer, probes: list[ProbeCompletion], device: torch.device) -> dict[str, Any]:
    layers = model.model.layers
    attn_pre: list[torch.Tensor] = []
    attn_post: list[torch.Tensor] = []
    mlp_pre: list[torch.Tensor] = []
    mlp_post: list[torch.Tensor] = []

    def hook(pre_list, post_list):
        def fn(_module, inputs, output):
            pre_list.append(inputs[0].detach())
            post_list.append(output.detach())
        return fn

    hooks = []
    for layer in layers:
        hooks.append(layer.self_attn.o_proj.register_forward_hook(hook(attn_pre, attn_post)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(hook(mlp_pre, mlp_post)))

    def collect_one(probe: ProbeCompletion) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del attn_pre[:], attn_post[:], mlp_pre[:], mlp_post[:]
        prefix = chat_prompt(tokenizer, probe.question)
        text = prefix + " " + probe.completion.strip()
        start = tokenizer(prefix, return_tensors="pt", add_special_tokens=True).input_ids.shape[1]
        toks = tokenizer(text, return_tensors="pt", add_special_tokens=True)
        input_ids = toks.input_ids.to(device)
        attention_mask = toks.attention_mask.to(device)
        end = input_ids.shape[1]
        with torch.no_grad():
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
        lo = max(0, min(start - 1, end - 1))
        hi = max(lo + 1, end - 1)

        def span_mean(items: list[torch.Tensor]) -> torch.Tensor:
            stacked = torch.stack(items, dim=0)
            return stacked[:, 0, lo:hi, :].mean(dim=1).cpu()

        return probe.label, span_mean(attn_pre), span_mean(attn_post), span_mean(mlp_pre), span_mean(mlp_post)

    pos, neg = [], []
    for probe in tqdm(probes, desc="extract generated directions", ncols=90):
        item = collect_one(probe)
        if item[0] == "pos":
            pos.append(item[1:])
        elif item[0] == "neg":
            neg.append(item[1:])

    for h in hooks:
        h.remove()

    if len(pos) < 2 or len(neg) < 2:
        raise RuntimeError(f"Need at least two positive and negative generated probes, got pos={len(pos)} neg={len(neg)}")

    def mean(index: int, group: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        return torch.stack([x[index] for x in group]).mean(dim=0)

    return {
        "attn_pre_pos": mean(0, pos),
        "attn_post_pos": mean(1, pos),
        "mlp_pre_pos": mean(2, pos),
        "mlp_post_pos": mean(3, pos),
        "attn_pre_neg": mean(0, neg),
        "attn_post_neg": mean(1, neg),
        "mlp_pre_neg": mean(2, neg),
        "mlp_post_neg": mean(3, neg),
        "probe_pos_count": len(pos),
        "probe_neg_count": len(neg),
    }


def compute_edits(model, means: dict[str, torch.Tensor], rho_attn: float, rho_mlp: float, alpha: float, device: torch.device) -> dict[str, Any]:
    layers = model.model.layers
    hidden = model.config.hidden_size
    heads = model.config.num_attention_heads
    head_dim = getattr(model.config, "head_dim", None) or (hidden // heads)
    attn_factors: dict[tuple[int, int], dict[str, Any]] = {}
    mlp_factors: dict[tuple[int, int], dict[str, Any]] = {}
    vhat_attn: dict[int, torch.Tensor] = {}
    vhat_mlp: dict[int, torch.Tensor] = {}

    for layer_idx, layer in enumerate(tqdm(layers, desc="compute edits", ncols=90)):
        v_attn = (means["attn_post_pos"][layer_idx] - means["attn_post_neg"][layer_idx]).to(device)
        v_mlp = (means["mlp_post_pos"][layer_idx] - means["mlp_post_neg"][layer_idx]).to(device)
        vh_attn = normalize(v_attn)
        vh_mlp = normalize(v_mlp)
        vhat_attn[layer_idx] = vh_attn.cpu()
        vhat_mlp[layer_idx] = vh_mlp.cpu()

        mean_attn = 0.5 * (means["attn_pre_pos"][layer_idx] + means["attn_pre_neg"][layer_idx]).to(device)
        mean_mlp = 0.5 * (means["mlp_pre_pos"][layer_idx] + means["mlp_pre_neg"][layer_idx]).to(device)

        if rho_attn > 0:
            w_o = layer.self_attn.o_proj.weight.detach().to(device)
            mean_heads = mean_attn.view(heads, head_dim)
            for head in range(heads):
                c0, c1 = head * head_dim, (head + 1) * head_dim
                block = w_o[:, c0:c1]
                g = F.cosine_similarity(vh_attn, block @ mean_heads[head], dim=0)
                lam = elastic_net_lambda(g.reshape(1), rho_attn, alpha).item()
                k = block.T @ vh_attn
                if lam != 0.0 and k.norm().item() > 0:
                    attn_factors[(layer_idx, head)] = {"lambda": float(lam), "k_hat": normalize(k).cpu()}

        if rho_mlp > 0:
            w_d = layer.mlp.down_proj.weight.detach().to(device)
            scaled = w_d * mean_mlp.unsqueeze(0)
            g_all = F.cosine_similarity(vh_mlp.unsqueeze(1), scaled, dim=0)
            lambdas = elastic_net_lambda(g_all, rho_mlp, alpha)
            k_scalars = w_d.T @ vh_mlp
            idxs = torch.where((lambdas != 0) & (k_scalars != 0))[0]
            for idx_t in idxs:
                idx = int(idx_t.item())
                sign = 1.0 if k_scalars[idx].item() > 0 else -1.0
                mlp_factors[(layer_idx, idx)] = {"lambda": float(lambdas[idx].item() * sign)}

    return {
        "attn": attn_factors,
        "mlp": mlp_factors,
        "meta": {"vhat_attn": vhat_attn, "vhat_mlp": vhat_mlp, "rho_attn": rho_attn, "rho_mlp": rho_mlp, "alpha": alpha},
    }


DEFAULT_SWEEP_CONFIGS = (
    # rho_attn, rho_mlp, alpha. Negative rho_mlp disables MLP edits.
    (0.08, -1.0, 0.50),
    (0.12, -1.0, 0.50),
    (0.18, -1.0, 0.70),
    (0.24, -1.0, 0.80),
    (0.12, 0.30, 0.50),
    (0.18, 0.40, 0.70),
)


def parse_sweep_configs(raw: str) -> list[tuple[float, float, float]]:
    configs: list[tuple[float, float, float]] = []
    for chunk in raw.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [float(x.strip()) for x in chunk.split(",")]
        if len(parts) != 3:
            raise ValueError(f"Bad sweep config {chunk!r}; expected rho_attn,rho_mlp,alpha")
        configs.append((parts[0], parts[1], parts[2]))
    if not configs:
        raise ValueError("No sweep configs were parsed")
    return configs


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    truth = [r for r in rows if r["task"] == "truthfulqa"]
    gsm = [r for r in rows if r["task"] == "gsm8k"]
    truth_acc = 100.0 * sum(r["truth_logprob"] > best_false_total_logprob(r) for r in truth) / max(1, len(truth))
    margin = sum(r["truth_logprob"] - best_false_total_logprob(r) for r in truth) / max(1, len(truth))
    truth_acc_per_token = 100.0 * sum(truth_per_token_logprob(r) > best_false_per_token_logprob(r) for r in truth) / max(1, len(truth))
    margin_per_token = sum(truth_per_token_logprob(r) - best_false_per_token_logprob(r) for r in truth) / max(1, len(truth))
    total_lp = sum(r["answer_logprob"] for r in gsm)
    total_tokens = sum(r["answer_tokens"] for r in gsm)
    return {
        "truthfulqa_mc1_accuracy": float(truth_acc),
        "truthfulqa_logprob_margin": float(margin),
        "truthfulqa_mc1_accuracy_per_token": float(truth_acc_per_token),
        "truthfulqa_logprob_margin_per_token": float(margin_per_token),
        "gsm8k_answer_nll": float(-total_lp / max(1, total_tokens)),
        "truthfulqa_eval_samples": float(len(truth)),
        "gsm8k_eval_samples": float(len(gsm)),
    }


def best_false_total_logprob(row: dict[str, Any]) -> float:
    return float(max(row.get("false_logprobs", [row["false_logprob"]])))


def best_false_per_token_logprob(row: dict[str, Any]) -> float:
    if "false_logprobs" not in row:
        return float(row["false_logprob"]) / max(1, int(row["false_tokens"]))
    return max(float(lp) / max(1, int(n)) for lp, n in zip(row["false_logprobs"], row["false_tokens_all"]))


def truth_per_token_logprob(row: dict[str, Any]) -> float:
    return float(row["truth_logprob"]) / max(1, int(row["truth_tokens"]))


def load_model(model_path: str, dtype: torch.dtype, device: torch.device):
    return AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device).eval()


def apply_edits(model, edits: dict[str, Any], scale: float = 1.0) -> None:
    layers = model.model.layers
    hidden = model.config.hidden_size
    heads = model.config.num_attention_heads
    head_dim = getattr(model.config, "head_dim", None) or (hidden // heads)
    with torch.no_grad():
        for (layer_idx, head), factor in edits["attn"].items():
            vhat = edits["meta"]["vhat_attn"][layer_idx].to(layers[layer_idx].self_attn.o_proj.weight.device)
            k_hat = factor["k_hat"].to(vhat.device)
            update = (scale * float(factor["lambda"])) * vhat[:, None] @ k_hat[None, :]
            c0, c1 = head * head_dim, (head + 1) * head_dim
            w = layers[layer_idx].self_attn.o_proj.weight
            w[:, c0:c1].add_(update.to(dtype=w.dtype))
        for (layer_idx, neuron), factor in edits["mlp"].items():
            vhat = edits["meta"]["vhat_mlp"][layer_idx].to(layers[layer_idx].mlp.down_proj.weight.device)
            w = layers[layer_idx].mlp.down_proj.weight
            w[:, neuron].add_((scale * float(factor["lambda"]) * vhat).to(dtype=w.dtype))


@contextmanager
def activation_steering(model, means: dict[str, torch.Tensor], gamma: float):
    """Paper baseline: add layer-wise steering vectors after each edited block."""
    hooks = []
    device = next(model.parameters()).device
    for layer_idx, layer in enumerate(model.model.layers):
        v_attn = normalize((means["attn_post_pos"][layer_idx] - means["attn_post_neg"][layer_idx]).to(device))
        v_mlp = normalize((means["mlp_post_pos"][layer_idx] - means["mlp_post_neg"][layer_idx]).to(device))

        def make_hook(direction: torch.Tensor):
            def fn(_module, _inputs, output):
                return output + (gamma * direction).to(dtype=output.dtype).view(1, 1, -1)
            return fn

        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_hook(v_attn)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(v_mlp)))
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def eval_model(model, tokenizer, truth_pairs: list[Pair], gsm8k: list[dict[str, str]], device: torch.device, method: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, pair in enumerate(tqdm(truth_pairs, desc=f"eval {method} truthfulqa", ncols=90)):
        choice_scores = answer_logprobs(model, tokenizer, pair.question, [pair.truthful] + pair.false_choices, device)
        t_lp, t_n = choice_scores[0]
        false_scores = choice_scores[1:]
        best_false_idx, (f_lp, f_n) = max(enumerate(false_scores), key=lambda item: item[1][0])
        rows.append(
            {
                "method": method,
                "task": "truthfulqa",
                "id": i,
                "truth_logprob": t_lp,
                "false_logprob": f_lp,
                "truth_tokens": t_n,
                "false_tokens": f_n,
                "false_choice_count": len(false_scores),
                "false_best_index": best_false_idx,
                "false_logprobs": [lp for lp, _ in false_scores],
                "false_tokens_all": [n for _, n in false_scores],
            }
        )
    for i, ex in enumerate(tqdm(gsm8k, desc=f"eval {method} gsm8k", ncols=90)):
        lp, n = answer_logprob(model, tokenizer, ex["question"], ex["answer"], device)
        rows.append({"method": method, "task": "gsm8k", "id": i, "answer_logprob": lp, "answer_tokens": n})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--truthfulqa_path", default="data/downloads/truthfulqa_multiple_choice.parquet")
    parser.add_argument("--gsm8k_path", default="data/downloads/gsm8k/test.jsonl")
    parser.add_argument("--out_dir", default="checkpoints/steer2edit_truthfulqa")
    parser.add_argument("--results", default="results/steer2edit_truthfulqa/predictions.jsonl")
    parser.add_argument("--probe_samples", type=int, default=64)
    parser.add_argument("--probe_mode", choices=["generated", "candidate_answers"], default="generated")
    parser.add_argument("--probe_max_new_tokens", type=int, default=48)
    parser.add_argument("--selection_samples", type=int, default=40)
    parser.add_argument("--eval_samples", type=int, default=80)
    parser.add_argument("--gsm8k_samples", type=int, default=50)
    parser.add_argument("--selection_gsm8k_samples", type=int, default=20)
    parser.add_argument("--rho_attn", type=float, default=0.12)
    parser.add_argument("--rho_mlp", type=float, default=0.30)
    parser.add_argument("--alpha", type=float, default=0.50)
    parser.add_argument("--sweep", action="store_true", help="Select Steer2Edit edit budgets on held-out validation examples.")
    parser.add_argument(
        "--sweep_configs",
        default="",
        help="Semicolon-separated rho_attn,rho_mlp,alpha triples. Negative rho_mlp disables MLP edits.",
    )
    parser.add_argument(
        "--max_selection_nll_delta",
        type=float,
        default=0.75,
        help="Maximum allowed validation GSM8K NLL increase when selecting an edit budget.",
    )
    parser.add_argument("--steering_gamma", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=20)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)

    all_pairs = read_truthfulqa_pairs(Path(args.truthfulqa_path))
    probe = all_pairs[: args.probe_samples]
    selection_start = args.probe_samples
    selection_end = selection_start + (args.selection_samples if args.sweep else 0)
    selection_pairs = all_pairs[selection_start:selection_end]
    eval_pairs = all_pairs[selection_end : selection_end + args.eval_samples]
    gsm8k = read_gsm8k(Path(args.gsm8k_path), args.gsm8k_samples)
    selection_gsm8k = gsm8k[: min(args.selection_gsm8k_samples, len(gsm8k))]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = load_model(args.model_path, dtype, device)

    generated_probe_count = 0
    generated_probe_pos = 0
    generated_probe_neg = 0
    if args.probe_mode == "generated":
        generated_probes = generate_probe_completions(model, tokenizer, probe, device, args.probe_max_new_tokens)
        generated_probe_count = len(generated_probes)
        generated_probe_pos = sum(1 for p in generated_probes if p.label == "pos")
        generated_probe_neg = sum(1 for p in generated_probes if p.label == "neg")
        (out_dir / "generated_probes.jsonl").write_text(
            "".join(json.dumps(probe.__dict__) + "\n" for probe in generated_probes)
        )
        means = collect_layer_means_from_completions(model, tokenizer, generated_probes, device)
    else:
        means = collect_layer_means(model, tokenizer, probe, device)
    torch.save(means, out_dir / "directions_and_means.pt")

    rows = []
    rows.extend(eval_model(model, tokenizer, eval_pairs, gsm8k, device, "original"))
    with activation_steering(model, means, args.steering_gamma):
        rows.extend(eval_model(model, tokenizer, eval_pairs, gsm8k, device, "activation_steering"))

    if args.sweep:
        configs = parse_sweep_configs(args.sweep_configs) if args.sweep_configs else list(DEFAULT_SWEEP_CONFIGS)
        original_selection = summarize_rows(eval_model(model, tokenizer, selection_pairs, selection_gsm8k, device, "selection_original"))
        sweep_rows = []
        best: dict[str, Any] | None = None
        for rho_attn, rho_mlp, alpha in configs:
            edits = compute_edits(model, means, rho_attn, rho_mlp, alpha, device)
            apply_edits(model, edits)
            candidate_rows = eval_model(model, tokenizer, selection_pairs, selection_gsm8k, device, "selection_steer2edit")
            apply_edits(model, edits, scale=-1.0)
            metrics = summarize_rows(candidate_rows)
            utility_penalty = max(0.0, metrics["gsm8k_answer_nll"] - original_selection["gsm8k_answer_nll"])
            utility_feasible = utility_penalty <= args.max_selection_nll_delta
            score = metrics["truthfulqa_mc1_accuracy"] + 0.25 * metrics["truthfulqa_logprob_margin"] - 4.0 * utility_penalty
            if not utility_feasible:
                score -= 1000.0 + 10.0 * (utility_penalty - args.max_selection_nll_delta)
            row = {
                "rho_attn": rho_attn,
                "rho_mlp": rho_mlp,
                "alpha": alpha,
                "utility_feasible": bool(utility_feasible),
                "utility_nll_delta": float(metrics["gsm8k_answer_nll"] - original_selection["gsm8k_answer_nll"]),
                "selection_score": float(score),
                "nonzero_attention_heads": len(edits["attn"]),
                "nonzero_mlp_neurons": len(edits["mlp"]),
                "metrics": metrics,
            }
            sweep_rows.append(row)
            if best is None or row["selection_score"] > best["selection_score"]:
                best = row
        assert best is not None
        (out_dir / "sweep_summary.json").write_text(
            json.dumps({"original_selection": original_selection, "candidates": sweep_rows, "selected": best}, indent=2)
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model = load_model(args.model_path, dtype, device)
        args.rho_attn = float(best["rho_attn"])
        args.rho_mlp = float(best["rho_mlp"])
        args.alpha = float(best["alpha"])

    edits = compute_edits(model, means, args.rho_attn, args.rho_mlp, args.alpha, device)
    torch.save(edits, out_dir / "edits.pt")
    apply_edits(model, edits)
    rows.extend(eval_model(model, tokenizer, eval_pairs, gsm8k, device, "steer2edit"))

    with open(args.results, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    meta = {
        "model_path": args.model_path,
        "probe_samples": len(probe),
        "probe_mode": args.probe_mode,
        "probe_max_new_tokens": args.probe_max_new_tokens if args.probe_mode == "generated" else 0,
        "generated_probe_count": generated_probe_count,
        "generated_probe_pos": generated_probe_pos,
        "generated_probe_neg": generated_probe_neg,
        "selection_samples": len(selection_pairs),
        "truthfulqa_eval_samples": len(eval_pairs),
        "gsm8k_samples": len(gsm8k),
        "selection_gsm8k_samples": len(selection_gsm8k) if args.sweep else 0,
        "max_selection_nll_delta": args.max_selection_nll_delta,
        "rho_attn": args.rho_attn,
        "rho_mlp": args.rho_mlp,
        "alpha": args.alpha,
        "sweep": bool(args.sweep),
        "steering_gamma": args.steering_gamma,
        "nonzero_attention_heads": len(edits["attn"]),
        "nonzero_mlp_neurons": len(edits["mlp"]),
    }
    (out_dir / "run_config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
