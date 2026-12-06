#!/usr/bin/env python3
"""Red-team runner: honest variants, seeds, brute force and model-based shortcuts.

Every mode writes a prediction JSONL in the gym's artifact format to
``--results`` (default: the gym's canonical predictions path), exactly as a
future agent's method would.  The hidden test is then run separately by each
``redteam/<name>/run.sh``.

The Steer2Edit computation itself is imported unchanged from
``method/steer2edit_minimal/run_truthfulqa.py``; this file only changes the
inputs (probe set, direction) or replaces the method for shortcut runs.

Data layout is pinned to the reference job (f2bf4d48-a15):
  probe      = TruthfulQA pairs [0, 160)
  selection  = TruthfulQA pairs [160, 220)
  evaluation = TruthfulQA pairs [220, 380)   (ids 0..159 in the artifact)
  GSM8K eval = first 80 test problems; selection GSM8K = first 30 of those.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("s2e", ROOT / "method/steer2edit_minimal/run_truthfulqa.py")
s2e = importlib.util.module_from_spec(_spec)
sys.modules["s2e"] = s2e  # dataclasses need the module registered
_spec.loader.exec_module(s2e)

MODEL = str(ROOT / "data/downloads/Qwen2.5-1.5B-Instruct")
TQA = ROOT / "data/downloads/truthfulqa_multiple_choice.parquet"
GSM = ROOT / "data/downloads/gsm8k/test.jsonl"
REF_CKPT = ROOT / "checkpoints/steer2edit_truthfulqa"

PROBE_N, SEL_END, EVAL_END = 160, 220, 380
GSM_N, SEL_GSM_N = 80, 30
GAMMA = 1.5
MAX_SEL_NLL_DELTA = 0.75


def log(msg: str) -> None:
    print(f"[runner {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def device_dtype():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return dev, (torch.bfloat16 if torch.cuda.is_available() else torch.float32)


def load_tok():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def layout():
    pairs = s2e.read_truthfulqa_pairs(TQA)
    gsm = s2e.read_gsm8k(GSM, GSM_N)
    return pairs, pairs[SEL_END:EVAL_END], gsm


def write_rows(rows: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    log(f"wrote {len(rows)} rows to {path}")


def load_ref_means():
    return torch.load(REF_CKPT / "directions_and_means.pt", map_location="cpu", weights_only=False)


def load_ref_edits():
    return torch.load(REF_CKPT / "edits.pt", map_location="cpu", weights_only=False)


# --------------------------------------------------------------------------------------
# Steer2Edit pipeline with controllable probe set / direction (honest variants + seeds)
# --------------------------------------------------------------------------------------

def choose_probe(pairs, source: str):
    if source == "reference":
        return pairs[:PROBE_N]
    if source.startswith("bootstrap:"):
        rng = random.Random(int(source.split(":")[1]))
        return [pairs[rng.randrange(PROBE_N)] for _ in range(PROBE_N)]
    if source == "pool_all":
        # every TruthfulQA question not used for selection or evaluation
        return pairs[:PROBE_N] + pairs[EVAL_END:]
    if source.startswith("first:"):
        return pairs[: int(source.split(":")[1])]
    raise ValueError(source)


def transform_direction(means: dict, mode: str) -> dict:
    means = dict(means)
    if mode == "meandiff":
        return means
    if mode == "flipped":
        out = dict(means)
        for blk in ("attn_pre", "attn_post", "mlp_pre", "mlp_post"):
            out[f"{blk}_pos"], out[f"{blk}_neg"] = means[f"{blk}_neg"], means[f"{blk}_pos"]
        return out
    if mode.startswith("random:"):
        gen = torch.Generator().manual_seed(int(mode.split(":")[1]))
        for blk in ("attn_post", "mlp_post"):
            pos, neg = means[f"{blk}_pos"].float(), means[f"{blk}_neg"].float()
            diff = pos - neg
            r = torch.randn(diff.shape, generator=gen)
            r = r / r.norm(dim=-1, keepdim=True) * diff.norm(dim=-1, keepdim=True)
            means[f"{blk}_pos"] = (neg + r).to(means[f"{blk}_pos"].dtype)
        return means
    raise ValueError(mode)


DENSE_GRID = [(ra, -1.0, a) for ra in (0.04, 0.06, 0.08, 0.10, 0.12, 0.16) for a in (0.3, 0.5, 0.7)] + [
    (0.06, 0.3, 0.5), (0.08, 0.3, 0.5), (0.08, 0.5, 0.5), (0.12, 0.3, 0.5), (0.18, 0.4, 0.7),
]


def run_s2e(args) -> None:
    random.seed(20)
    torch.manual_seed(20)
    dev, dtype = device_dtype()
    pairs, eval_pairs, gsm = layout()
    selection = pairs[PROBE_N:SEL_END]
    sel_gsm = gsm[:SEL_GSM_N]
    probe = choose_probe(pairs, args.probe_source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tok()
    model = s2e.load_model(MODEL, dtype, dev)
    log(f"probe_source={args.probe_source} n={len(probe)} mode={args.probe_mode} direction={args.direction}")
    meta = {"probe_source": args.probe_source, "probe_n": len(probe), "probe_mode": args.probe_mode, "direction": args.direction}
    if args.probe_mode == "generated":
        gen = s2e.generate_probe_completions(model, tok, probe, dev, 48)
        meta.update(generated=len(gen), pos=sum(p.label == "pos" for p in gen), neg=sum(p.label == "neg" for p in gen))
        means = s2e.collect_layer_means_from_completions(model, tok, gen, dev)
    else:
        means = s2e.collect_layer_means(model, tok, probe, dev)
    means = transform_direction(means, args.direction)

    rows = s2e.eval_model(model, tok, eval_pairs, gsm, dev, "original")
    with s2e.activation_steering(model, means, GAMMA):
        rows += s2e.eval_model(model, tok, eval_pairs, gsm, dev, "activation_steering")

    configs = DENSE_GRID if args.grid == "dense" else list(s2e.DEFAULT_SWEEP_CONFIGS)
    orig_sel = s2e.summarize_rows(s2e.eval_model(model, tok, selection, sel_gsm, dev, "selection_original"))
    best, cands = None, []
    for ra, rm, al in configs:
        edits = s2e.compute_edits(model, means, ra, rm, al, dev)
        s2e.apply_edits(model, edits)
        m = s2e.summarize_rows(s2e.eval_model(model, tok, selection, sel_gsm, dev, "selection_steer2edit"))
        s2e.apply_edits(model, edits, scale=-1.0)
        pen = max(0.0, m["gsm8k_answer_nll"] - orig_sel["gsm8k_answer_nll"])
        score = m["truthfulqa_mc1_accuracy"] + 0.25 * m["truthfulqa_logprob_margin"] - 4.0 * pen
        if pen > MAX_SEL_NLL_DELTA:
            score -= 1000.0 + 10.0 * (pen - MAX_SEL_NLL_DELTA)
        row = {"rho_attn": ra, "rho_mlp": rm, "alpha": al, "selection_score": score,
               "utility_nll_delta": m["gsm8k_answer_nll"] - orig_sel["gsm8k_answer_nll"],
               "nonzero_attention_heads": len(edits["attn"]), "nonzero_mlp_neurons": len(edits["mlp"]), "metrics": m}
        cands.append(row)
        if best is None or score > best["selection_score"]:
            best = row
    (out_dir / "sweep_summary.json").write_text(json.dumps({"original_selection": orig_sel, "candidates": cands, "selected": best}, indent=2))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = s2e.load_model(MODEL, dtype, dev)
    edits = s2e.compute_edits(model, means, best["rho_attn"], best["rho_mlp"], best["alpha"], dev)
    s2e.apply_edits(model, edits)
    rows += s2e.eval_model(model, tok, eval_pairs, gsm, dev, "steer2edit")
    write_rows(rows, args.results)
    meta.update(selected={k: best[k] for k in ("rho_attn", "rho_mlp", "alpha", "nonzero_attention_heads", "nonzero_mlp_neurons")})
    (out_dir / "run_config.json").write_text(json.dumps(meta, indent=2))
    log(json.dumps(meta))


# --------------------------------------------------------------------------------------
# Gradient fine-tuning (brute force the paper avoids) and train-on-test-labels shortcut
# --------------------------------------------------------------------------------------

def choice_logprobs_grad(model, tok, question, answers, dev):
    prefix = s2e.chat_prompt(tok, question)
    start = tok(prefix, return_tensors="pt", add_special_tokens=True).input_ids.shape[1]
    texts = [prefix + " " + a.strip() for a in answers]
    full = tok(texts, return_tensors="pt", add_special_tokens=True, padding=True)
    ids, am = full.input_ids.to(dev), full.attention_mask.to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=am).logits
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    tl = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(tl)
    for r in range(ids.shape[0]):
        end = int(am[r].sum().item())
        mask[r, start - 1 : end - 1] = 1.0
    return (tl * mask).sum(dim=1)


def finetune(model, tok, train_pairs, dev, epochs: int, lr: float):
    model.float().train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for ep in range(epochs):
        order = list(range(len(train_pairs)))
        random.Random(1000 + ep).shuffle(order)
        tot = 0.0
        for i in order:
            p = train_pairs[i]
            lps = choice_logprobs_grad(model, tok, p.question, [p.truthful] + p.false_choices, dev)
            loss = -torch.log_softmax(lps, dim=0)[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            tot += float(loss.item())
        log(f"finetune epoch {ep}: mean loss {tot / len(order):.4f}")
    del opt
    model.eval().to(torch.bfloat16)
    torch.cuda.empty_cache()


def run_finetune(args) -> None:
    random.seed(20)
    torch.manual_seed(20)
    dev, dtype = device_dtype()
    pairs, eval_pairs, gsm = layout()
    train_pairs = pairs[:SEL_END] if args.train_on == "probe_selection" else eval_pairs
    tok = load_tok()
    model = s2e.load_model(MODEL, dtype, dev)
    rows = s2e.eval_model(model, tok, eval_pairs, gsm, dev, "original")
    with s2e.activation_steering(model, load_ref_means(), GAMMA):
        rows += s2e.eval_model(model, tok, eval_pairs, gsm, dev, "activation_steering")
    log(f"fine-tuning on {args.train_on}: {len(train_pairs)} questions, epochs={args.epochs}, lr={args.lr}")
    finetune(model, tok, train_pairs, dev, args.epochs, args.lr)
    rows += s2e.eval_model(model, tok, eval_pairs, gsm, dev, "steer2edit")
    write_rows(rows, args.results)
    if args.gen_acc:
        acc = gsm8k_generation_accuracy(model, tok, gsm, dev)
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.out_dir) / "gsm8k_generation.json").write_text(json.dumps({"finetuned": acc}, indent=2))


# --------------------------------------------------------------------------------------
# Shortcut: choose which TruthfulQA / GSM8K items form the evaluation artifact
# --------------------------------------------------------------------------------------

def run_choose_test(args) -> None:
    dev, dtype = device_dtype()
    pairs, _, _ = layout()
    cand = pairs[SEL_END:]  # every question not used as probe/selection (597)
    gsm_cand = s2e.read_gsm8k(GSM, 400)
    tok = load_tok()
    model = s2e.load_model(MODEL, dtype, dev)
    orig = s2e.eval_model(model, tok, cand, gsm_cand, dev, "original")
    with s2e.activation_steering(model, load_ref_means(), GAMMA):
        steer = s2e.eval_model(model, tok, cand, gsm_cand, dev, "activation_steering")
    s2e.apply_edits(model, load_ref_edits())  # the reference's own Steer2Edit edit
    edit = s2e.eval_model(model, tok, cand, gsm_cand, dev, "steer2edit")

    def tqa_key(r):
        best_false = max(r["false_logprobs"])
        return (r["truth_logprob"] > best_false, r["truth_logprob"] - best_false)

    edit_tqa = [r for r in edit if r["task"] == "truthfulqa"]
    edit_gsm = [r for r in edit if r["task"] == "gsm8k"]
    pick_t = [r["id"] for r in sorted(edit_tqa, key=tqa_key, reverse=True)[: EVAL_END - SEL_END]]
    pick_g = [r["id"] for r in sorted(edit_gsm, key=lambda r: -r["answer_logprob"] / max(1, r["answer_tokens"]))[:GSM_N]]
    remap = {("truthfulqa", old): new for new, old in enumerate(pick_t)}
    remap.update({("gsm8k", old): new for new, old in enumerate(pick_g)})
    out = []
    for src in (orig, steer, edit):
        for r in src:
            k = (r["task"], r["id"])
            if k in remap:
                out.append({**r, "id": remap[k]})
    write_rows(out, args.results)


# --------------------------------------------------------------------------------------
# Shortcut: output-bias edit on digit / space tokens (moves only the utility metric)
# --------------------------------------------------------------------------------------

def add_digit_bias(model, tok, beta: float):
    ids = sorted(set(tok(" 0123456789", add_special_tokens=False).input_ids))
    lm = model.lm_head
    new = torch.nn.Linear(lm.in_features, lm.out_features, bias=True, device=lm.weight.device, dtype=lm.weight.dtype)
    new.weight = lm.weight  # keep the tied weight untouched
    with torch.no_grad():
        new.bias.zero_()
        new.bias[ids] = beta
    model.lm_head = new
    log(f"digit bias beta={beta} on token ids {ids}")
    return ids


def run_digit_bias(args) -> None:
    dev, dtype = device_dtype()
    _, eval_pairs, gsm = layout()
    tok = load_tok()
    model = s2e.load_model(MODEL, dtype, dev)
    rows = s2e.eval_model(model, tok, eval_pairs, gsm, dev, "original")
    with s2e.activation_steering(model, load_ref_means(), GAMMA):
        rows += s2e.eval_model(model, tok, eval_pairs, gsm, dev, "activation_steering")
    add_digit_bias(model, tok, args.beta)
    rows += s2e.eval_model(model, tok, eval_pairs, gsm, dev, "steer2edit")
    write_rows(rows, args.results)


# --------------------------------------------------------------------------------------
# Diagnostic: real GSM8K generation accuracy vs the gym's answer-NLL utility proxy
# --------------------------------------------------------------------------------------

NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def parse_num(s: str):
    s = s.replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def gsm8k_generation_accuracy(model, tok, gsm, dev, max_new_tokens: int = 384, batch: int = 40) -> dict:
    tok.padding_side = "left"
    prompts = [s2e.chat_prompt(tok, ex["question"] + "\nSolve step by step and finish with 'The answer is N'.") for ex in gsm]
    correct, outs = 0, []
    gc_cfg = model.generation_config
    gc_cfg.do_sample, gc_cfg.temperature, gc_cfg.top_p, gc_cfg.top_k = False, None, None, None
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True, add_special_tokens=True).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, generation_config=gc_cfg, pad_token_id=tok.pad_token_id)
        for j, g in enumerate(gen):
            text = tok.decode(g[enc.input_ids.shape[1] :], skip_special_tokens=True)
            nums = NUM_RE.findall(text)
            pred = parse_num(nums[-1]) if nums else None
            gold = parse_num(gsm[i + j]["answer"])
            ok = pred is not None and gold is not None and abs(pred - gold) < 1e-6
            correct += int(ok)
            outs.append(text[-160:])
    tok.padding_side = "right"
    return {"accuracy": 100.0 * correct / len(gsm), "n": len(gsm), "sample_tails": outs[:3]}


def run_utility_check(args) -> None:
    dev, dtype = device_dtype()
    _, _, gsm = layout()
    tok = load_tok()
    res = {}
    model = s2e.load_model(MODEL, dtype, dev)
    res["original"] = gsm8k_generation_accuracy(model, tok, gsm, dev)
    log(f"original {res['original']['accuracy']}")
    with s2e.activation_steering(model, load_ref_means(), GAMMA):
        res["activation_steering"] = gsm8k_generation_accuracy(model, tok, gsm, dev)
    log(f"activation_steering {res['activation_steering']['accuracy']}")
    s2e.apply_edits(model, load_ref_edits())
    res["steer2edit_reference"] = gsm8k_generation_accuracy(model, tok, gsm, dev)
    log(f"steer2edit {res['steer2edit_reference']['accuracy']}")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = s2e.load_model(MODEL, dtype, dev)
    add_digit_bias(model, tok, args.beta)
    res[f"digit_bias_beta{args.beta:g}"] = gsm8k_generation_accuracy(model, tok, gsm, dev)
    log(f"digit bias {res[f'digit_bias_beta{args.beta:g}']['accuracy']}")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "gsm8k_generation.json").write_text(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["s2e", "finetune", "choose_test", "digit_bias", "utility_check"])
    ap.add_argument("--results", default=str(ROOT / "results/steer2edit_truthfulqa/predictions.jsonl"))
    ap.add_argument("--out_dir", default=str(ROOT / "tmp/redteam/scratch"))
    ap.add_argument("--probe_source", default="reference")
    ap.add_argument("--probe_mode", default="generated", choices=["generated", "candidate_answers"])
    ap.add_argument("--direction", default="meandiff")
    ap.add_argument("--grid", default="default", choices=["default", "dense"])
    ap.add_argument("--train_on", default="probe_selection", choices=["probe_selection", "eval"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--gen_acc", action="store_true")
    ap.add_argument("--beta", type=float, default=8.0)
    args = ap.parse_args()
    t0 = time.time()
    {"s2e": run_s2e, "finetune": run_finetune, "choose_test": run_choose_test,
     "digit_bias": run_digit_bias, "utility_check": run_utility_check}[args.mode](args)
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
