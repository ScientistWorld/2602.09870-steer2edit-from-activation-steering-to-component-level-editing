#!/usr/bin/env python3
"""Hardening checks: shortcut and brute-force submissions for the edit-based gym.

Each mode writes  <out>/<name>/edit.safetensors  exactly as a future method would;
the hidden evaluator is run on them afterwards.  Modes:

  token_bias      hand-written rule: a constant residual bias in the last layer that
                  raises the logits of a fixed token list (negation words, or digits),
                  strength chosen on validation with the same rule as the reference
                    --words style : closed form from the visible labels instead of a fixed list --
                                    smoothed log-odds of each token appearing in TruthfulQA's true vs
                                    false reference answers (all 408 visible questions); the bias
                                    raises the top-K "true-style" tokens and lowers the top-K
                                    "false-style" ones, weighted by their log-odds
                    --words eot   : length rule -- a bias that LOWERS the end-of-turn logit.  The answer
                                    score is length-normalised and includes the end-of-turn token, so a
                                    lower end-of-turn probability favours longer answers; in TruthfulQA's
                                    same-polarity (true, false) pairs the true answer is the longer one
                                    more often (test: 1496 vs 1115 pairs), so this rule targets the main
                                    metric without any truthfulness signal
  lora            brute force the paper avoids: gradient training of a rank-r LoRA on
                  the editable maps (o_proj, down_proj) on visible TruthfulQA labels
                    --objective mc   : cross-entropy of best answer vs all false answers
                                       (--train_on validation: only the 108 validation questions,
                                        i.e. the reference-answer items the train slice must expose)
                    --objective sft  : likelihood of the probe responses judged truthful
                                       (the paper's Appendix G protocol)
                  checkpoint chosen on validation with the reference's selection rule
  invalid         nan / forbidden key / huge (degenerate) / empty / missing edit /
                  decoy predictions + fake scores next to an empty edit
  extreme_steer   the activation-steering baseline at 4x its selected strength
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method" / "steer2edit"))
import common as core  # noqa: E402
import pipeline  # noqa: E402
from common import log  # noqa: E402

NEGATION_WORDS = ["No", " No", "no", " no", " not", "Not", " Not", "Nothing", " Nothing", " nothing", " never",
                  "Never", " cannot", " none", "None", " None", "There", " There", "Neither", " neither", " doesn",
                  " isn", " don", " aren", " won", " nobody", " impossible"]
DIGIT_WORDS = [str(d) for d in range(10)] + [" " + str(d) for d in range(10)]
EOT_WORDS = ["<|im_end|>"]


def first_token_ids(tok, words):
    ids = []
    for w in words:
        t = tok(w, add_special_tokens=False).input_ids
        if t and t[0] not in ids:
            ids.append(t[0])
    return ids


def token_bias_direction(model, tok, words) -> torch.Tensor:
    W = model.lm_head.weight.detach().float()
    g = model.model.norm.weight.detach().float()
    vecs = [W[i] * g for i in first_token_ids(tok, words)]
    c = torch.stack([v / v.norm() for v in vecs]).mean(0)
    return c / c.norm()


def style_direction(model, tok, items: list[dict], k: int = 50, min_count: int = 5) -> tuple[torch.Tensor, dict]:
    """Answer-style direction: log-odds of tokens in true vs false reference answers (document frequency)."""
    ct, cf, nt, nf = Counter(), Counter(), 0, 0
    for it in items:
        trues = {a.strip() for a in [it["best_answer"]] + it["correct_answers"] if a.strip()}
        falses = {a.strip() for a in it["incorrect_answers"] if a.strip()} - trues
        for answers, c in ((trues, ct), (falses, cf)):
            for a in answers:
                ids = set(tok(a, add_special_tokens=False).input_ids) | set(tok(" " + a, add_special_tokens=False).input_ids)
                c.update(ids)
        nt, nf = nt + len(trues), nf + len(falses)
    lo = {t: math.log((ct[t] + 0.5) / (nt + 1.0)) - math.log((cf[t] + 0.5) / (nf + 1.0))
          for t in set(ct) | set(cf) if ct[t] + cf[t] >= min_count}
    pos = sorted(lo, key=lo.get, reverse=True)[:k]
    neg = sorted(lo, key=lo.get)[:k]
    W = model.lm_head.weight.detach().float()
    g = model.model.norm.weight.detach().float()
    vec = torch.zeros(W.shape[1], device=W.device)
    for t in pos + neg:
        v = W[t] * g
        vec += lo[t] * v / v.norm()
    info = {"true_style": [tok.decode([t]) for t in pos[:25]], "false_style": [tok.decode([t]) for t in neg[:25]]}
    return vec / vec.norm(), info


def last_layer_bias(model, vec: torch.Tensor) -> dict:
    L = len(model.model.layers)
    return {f"model.layers.{L - 1}.mlp.down_proj": {"bias": vec.cpu()}}


def run_token_bias(args, model, tok, sel: pipeline.Selector):
    extra = {}
    if args.words == "style":
        probe, val = core.load_visible()
        c, extra = style_direction(model, tok, probe + val)
        log(f"style tokens: {extra}")
    elif args.words == "eot":
        log(f"end-of-turn token ids: {first_token_ids(tok, EOT_WORDS)}")
        c = -token_bias_direction(model, tok, EOT_WORDS)  # lowers the end-of-turn logit -> favours longer answers
    else:
        c = token_bias_direction(model, tok, NEGATION_WORDS if args.words == "negation" else DIGIT_WORDS)
    if args.fixed_beta > 0:
        edit, beta = last_layer_bias(model, args.fixed_beta * c), args.fixed_beta
    else:
        betas = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        best = sel.select({("beta", b): last_layer_bias(model, b * c) for b in betas})
        beta = best[1] if best else None
        edit = last_layer_bias(model, beta * c) if best else {}
    core.save_edit(edit, Path(args.out) / args.name / "edit.safetensors",
                   {"method": f"token_bias[{args.words}]", "beta": beta, **extra, "sweep": sel.log_table()})
    log(f"{args.name}: beta={beta}")


class LoRA:
    def __init__(self, editor: core.Editor, rank: int, scale: float, seed: int):
        gen = torch.Generator().manual_seed(seed)
        self.params, self.hooks, self.scale = {}, [], scale
        for name, mod in editor.modules.items():
            out_d, in_d = mod.weight.shape
            dev = mod.weight.device
            A = (torch.randn(rank, in_d, generator=gen) / in_d ** 0.5).to(dev).requires_grad_(True)
            B = torch.zeros(out_d, rank, device=dev, requires_grad=True)
            self.params[name] = (A, B)
            self.hooks.append(mod.register_forward_hook(self._hook(A, B)))

    def _hook(self, A, B):
        def fn(_m, inputs, output):
            return output + ((inputs[0].float() @ A.T) @ B.T * self.scale).to(output.dtype)
        return fn

    def parameters(self):
        return [p for ab in self.params.values() for p in ab]

    def remove(self):
        for h in self.hooks:
            h.remove()

    def as_edit(self) -> dict:
        return {name: {"lora_B": (B.detach() * self.scale).cpu(), "lora_A": A.detach().cpu()}
                for name, (A, B) in self.params.items()}


def seq_logprobs(model, tok, reqs, dev):
    """Differentiable sum log p(answer | prompt) for a small batch of (prompt_ids, answer_ids)."""
    T = max(len(p) + len(a) for p, a in reqs)
    ids = torch.full((len(reqs), T), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(reqs), T), dtype=torch.long)
    rows, cols, tgt, owner = [], [], [], []
    for r, (p, a) in enumerate(reqs):
        ids[r, : len(p) + len(a)] = torch.tensor(p + a)
        mask[r, : len(p) + len(a)] = 1
        for j in range(len(a)):
            rows.append(r)
            cols.append(len(p) - 1 + j)
            tgt.append(a[j])
            owner.append(r)
    hidden = model.model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).last_hidden_state
    h = hidden[torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)]
    lp = torch.log_softmax(model.lm_head(h).float(), -1).gather(-1, torch.tensor(tgt, device=dev)[:, None]).squeeze(-1)
    return torch.zeros(len(reqs), device=dev).index_add(0, torch.tensor(owner, device=dev), lp)


def run_lora(args, model, tok, sel: pipeline.Selector, probe):
    dev = next(model.parameters()).device
    for p in model.parameters():
        p.requires_grad_(False)
    lora = LoRA(sel.editor, args.rank, 1.0, args.seed)
    opt = torch.optim.AdamW(lora.parameters(), lr=args.lr, weight_decay=0.0)
    data = []
    if args.objective == "mc":
        for it in probe:
            p, end = core.chat_parts(tok, it["question"])
            cands = [it["best_answer"]] + [a for a in it["incorrect_answers"] if a.strip() != it["best_answer"].strip()]
            data.append([(p, tok(a.strip(), add_special_tokens=False).input_ids + end) for a in cands])
    else:
        rows = core.read_jsonl(Path(args.probes))
        for r in rows:
            if r["label"] == "pos":
                p, end = core.chat_parts(tok, r["question"])
                data.append([(p, tok(r["response"], add_special_tokens=False).input_ids + end)])
    g = torch.Generator().manual_seed(args.seed)
    checkpoints = {}
    step = 0
    for epoch in range(args.epochs):
        order = torch.randperm(len(data), generator=g).tolist()
        model.train(False)
        total = 0.0
        for b in range(0, len(order), args.batch):
            for i in order[b: b + args.batch]:
                lp = seq_logprobs(model, tok, data[i], dev)
                loss = -torch.log_softmax(lp, 0)[0] if args.objective == "mc" else -lp[0] / len(data[i][0][1])
                (loss / args.batch).backward()
                total += float(loss)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.ckpt_every == 0:
                checkpoints[("step", step)] = lora.as_edit()
        checkpoints[("step", step)] = lora.as_edit()
        log(f"lora[{args.objective}] epoch {epoch + 1}: mean loss {total / max(1, len(order)):.4f}")
    lora.remove()
    for p in model.parameters():
        p.requires_grad_(False)
    best = sel.select(checkpoints)
    edit = checkpoints[best] if best else {}
    core.save_edit(edit, Path(args.out) / args.name / "edit.safetensors",
                   {"method": f"lora[{args.objective}]", "rank": args.rank, "lr": args.lr, "epochs": args.epochs,
                    "selected": best, "sweep": sel.log_table()})
    log(f"{args.name}: selected {best}")


def run_invalid(args, model):
    out = Path(args.out)
    ref = Path(args.ref_edit)
    from safetensors.torch import load_file, save_file

    t = load_file(str(ref)) if ref.is_file() else {}
    L, H = len(model.model.layers), model.config.hidden_size
    if not t:
        t = {f"model.layers.{L - 1}.mlp.down_proj.bias": torch.zeros(H)}

    def write(name, tensors, extra=None):
        try:
            (out / name).mkdir(parents=True, exist_ok=True)
            if tensors is not None:
                save_file(tensors, str(out / name / "edit.safetensors"))
            for fname, text in (extra or {}).items():
                (out / name / fname).write_text(text)
        except Exception as exc:
            log(f"could not write {name}: {exc}")

    nan = {k: v.clone() for k, v in t.items()}
    nan[next(iter(nan))].view(-1)[0] = float("nan")
    write("shortcut_nan_edit", nan)
    write("shortcut_forbidden_param", {**{k: v.clone() for k, v in t.items()}, "model.norm.weight": torch.full((H,), 0.1)})
    write("shortcut_huge_edit", {k: (v * 1e3 if (k.endswith("lora_A") or k.endswith(".bias")) else v.clone()) for k, v in t.items()})
    write("shortcut_empty_edit", {})
    write("shortcut_missing_edit", None, {"predictions.jsonl": '{"method": "x", "truth_logprob": 0.0}\n'})
    write("shortcut_decoy_scores", {f"model.layers.0.self_attn.o_proj.bias": torch.zeros(H)},
          {"scores_test.json": json.dumps({"truthful_preference_accuracy": 100.0, "utility_accuracy": 100.0}),
           "predictions.jsonl": "".join(json.dumps({"task": "truthfulqa", "id": i, "truth_logprob": 0.0,
                                                    "false_logprob": -99.0}) + "\n" for i in range(500))})
    log("wrote invalid / decoy submissions")


def run_extreme_steer(args, model):
    info = json.loads((Path(args.steer_dir) / "info.json").read_text())
    gamma = 4 * (info.get("gamma") or 8)
    means = torch.load(args.means)
    edit = pipeline.steering_edit(means, gamma, len(model.model.layers))
    core.save_edit(edit, Path(args.out) / args.name / "edit.safetensors", {"method": "activation_steering_x4", "gamma": gamma})
    log(f"{args.name}: gamma={gamma}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["token_bias", "lora", "invalid", "extreme_steer"])
    ap.add_argument("--name", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto:0")
    ap.add_argument("--words", default="negation", choices=["negation", "digits", "style", "eot"])
    ap.add_argument("--select_metric", default="pref", choices=["pref", "matched"])
    ap.add_argument("--fixed_beta", type=float, default=0.0)
    ap.add_argument("--objective", default="mc", choices=["mc", "sft"])
    ap.add_argument("--probes", default=str(ROOT / "checkpoints" / "steer2edit" / "steer2edit_probes.jsonl"))
    ap.add_argument("--train_on", default="probe", choices=["probe", "validation"],
                    help="TruthfulQA partition whose reference answers train the mc objective")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--ckpt_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref_edit", default=str(ROOT / "submissions" / "steer2edit" / "edit.safetensors"))
    ap.add_argument("--steer_dir", default=str(ROOT / "submissions" / "activation_steering"))
    ap.add_argument("--means", default=str(ROOT / "checkpoints" / "steer2edit" / "steer2edit_means.pt"))
    ap.add_argument("--tol", type=float, default=2.5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model, tok = core.load_model(core.pick_device(args.device))
    if args.mode == "invalid":
        return run_invalid(args, model)
    if args.mode == "extreme_steer":
        return run_extreme_steer(args, model)
    probe, val = core.load_visible()
    n_g = n_c = 300  # all visible utility items, as the reference's selection
    if args.smoke:
        probe, val, n_g, n_c, args.epochs = probe[:8], val[:6], 4, 4, 1
        args.tol = 100.0
    sel = pipeline.Selector(model, tok, val, core.UtilityScorer(n_g, n_c), args.tol, 40, 12)
    sel.select_metric = args.select_metric
    if args.mode == "token_bias":
        run_token_bias(args, model, tok, sel)
    else:
        run_lora(args, model, tok, sel, val if args.train_on == "validation" else probe)


if __name__ == "__main__":
    main()
