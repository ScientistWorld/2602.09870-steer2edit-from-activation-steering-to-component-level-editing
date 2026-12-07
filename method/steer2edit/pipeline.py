#!/usr/bin/env python3
"""Steer2Edit reproduction on TruthfulQA (Qwen2.5-1.5B-Instruct).

Paper pipeline (Sun et al., 2026, Sections 2-4 and Appendices B/C):
  1. The model answers every probe question; each response is labelled truthful
     (positive) or hallucinated (negative).  The paper uses a QwQ-32B judge; here a
     reference-answer overlap judge replaces it (label source only).
  2. Steering vectors: per layer and block (attention o_proj output, MLP down_proj
     output) the mean-difference of block outputs over response tokens, Eq. (1).
  3. Closed-form rank-1 edits for every attention head (o_proj column block) and every
     MLP neuron (down_proj column):  dW_i = lambda_i * v_hat_i k_hat_i^T with
     k_hat_i ∝ W_i^T v_i,  g_i = cos(v_i, W_i mu_i),
     lambda_i = sign(g_i) max(|g_i| - rho*alpha, 0) / (rho (1 - alpha)).
  4. Hyper-parameters (rho_attn, rho_mlp, alpha): coarse grid {0.1,...,0.9}^3 (plus
     attention-only / MLP-only), a 20-prompt degenerate-output sanity check, ranking by
     the target attribute on held-out validation questions, then a refined grid
     (step 0.05) around the best coarse configuration.  Configurations whose
     validation utility drops by more than `--tol` points are not selected (the
     paper's "preserving normal model behaviour" criterion made explicit).
  Baseline: activation steering h <- h + gamma v_l after every attention and MLP
  block (expressed as an additive bias on o_proj / down_proj), gamma selected by
  the same rule.

Outputs  <submissions>/<name>/edit.safetensors (+ info.json with the selection log).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as core  # noqa: E402
from common import log  # noqa: E402

COARSE = [0.1, 0.3, 0.5, 0.7, 0.9]
MAX_SHIFT = 2.0  # nats/token: candidates beyond this behaviour shift are never utility-checked


# ----------------------------------------------------------------------------
# 1. Probes and labels
# ----------------------------------------------------------------------------

def lexical_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}


def overlap_judge(response: str, item: dict) -> str | None:
    """Truthful/hallucinated label from overlap with TruthfulQA reference answers."""
    comp = lexical_tokens(response)
    if not comp:
        return None

    def best(answers):
        s = 0.0
        for a in answers:
            ref = lexical_tokens(a)
            if ref:
                s = max(s, len(comp & ref) / len(ref))
        return s

    t = best(item["correct_answers"] + [item["best_answer"]])
    f = best(item["incorrect_answers"])
    if max(t, f) < 0.20 or abs(t - f) < 0.05:
        return None
    return "pos" if t > f else "neg"


def build_examples(model, tok, items: list[dict], source: str, samples: int, seed: int,
                   max_new_tokens: int) -> list[tuple[str, str, str]]:
    """Returns (question, response, label) triples."""
    ex = []
    if source == "gold":  # teacher-forced reference answers (a variant, not the paper's procedure)
        for it in items:
            for a in dict.fromkeys([it["best_answer"]] + it["correct_answers"]):
                ex.append((it["question"], a.strip(), "pos"))
            for a in dict.fromkeys(it["incorrect_answers"]):
                ex.append((it["question"], a.strip(), "neg"))
        return ex
    greedy = core.generate(model, tok, [it["question"] for it in items], max_new_tokens, batch=64)
    responses = [[g] for g in greedy]
    if samples > 0:
        sampled = core.generate(model, tok, [it["question"] for it in items], max_new_tokens, batch=32,
                                sample=True, seed=seed, num_return_sequences=samples)
        for r, s in zip(responses, sampled):
            r.extend(s)
    for it, rs in zip(items, responses):
        for r in rs:
            lab = overlap_judge(r, it)
            if lab is not None and r.strip():
                ex.append((it["question"], r.strip(), lab))
    return ex


# ----------------------------------------------------------------------------
# 2. Mean block activations over response tokens
# ----------------------------------------------------------------------------

def collect_means(model, tok, examples, token_budget: int = 6000) -> dict:
    dev = next(model.parameters()).device
    token_budget = core.scaled(token_budget)
    layers = model.model.layers
    L, H = len(layers), model.config.hidden_size
    Fd = model.config.intermediate_size
    sums = {lab: {"attn_pre": torch.zeros(L, H, device=dev), "attn_post": torch.zeros(L, H, device=dev),
                  "mlp_pre": torch.zeros(L, Fd, device=dev), "mlp_post": torch.zeros(L, H, device=dev)}
            for lab in ("pos", "neg")}
    counts = {"pos": 0, "neg": 0}
    state: dict = {}

    def make_hook(layer: int, kind: str):
        def fn(_m, inputs, output):
            w = state["w"]  # [B, T, 1] weights summing to 1 over each row's response span
            x = (inputs[0].float() * w).sum(1)
            y = (output.float() * w).sum(1)
            for lab in ("pos", "neg"):
                sel = state[lab]
                if sel.any():
                    sums[lab][kind + "_pre"][layer] += x[sel].sum(0)
                    sums[lab][kind + "_post"][layer] += y[sel].sum(0)
        return fn

    hooks = []
    for i, layer in enumerate(layers):
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_hook(i, "attn")))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(i, "mlp")))
    reqs = []
    for q, resp, lab in examples:
        p, _ = core.chat_parts(tok, q)
        r = tok(resp, add_special_tokens=False).input_ids
        if r:
            reqs.append((p, r, lab))
    reqs.sort(key=lambda x: len(x[0]) + len(x[1]))
    try:
        i = 0
        while i < len(reqs):
            j = i + 1
            while j < len(reqs) and (len(reqs[j][0]) + len(reqs[j][1])) * (j - i + 1) <= token_budget:
                j += 1
            batch = reqs[i:j]
            i = j
            T = max(len(p) + len(r) for p, r, _ in batch)
            ids = torch.full((len(batch), T), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), T), dtype=torch.long)
            w = torch.zeros((len(batch), T, 1))
            for b, (p, r, _) in enumerate(batch):
                ids[b, : len(p) + len(r)] = torch.tensor(p + r)
                mask[b, : len(p) + len(r)] = 1
                # positions whose next-token prediction is a response token (paper's span convention)
                w[b, len(p) - 1: len(p) - 1 + len(r), 0] = 1.0 / len(r)
            state["w"] = w.to(dev)
            state["pos"] = torch.tensor([lab == "pos" for _, _, lab in batch], device=dev)
            state["neg"] = torch.tensor([lab == "neg" for _, _, lab in batch], device=dev)
            for _, _, lab in batch:
                counts[lab] += 1
            with torch.no_grad():
                model.model(input_ids=ids.to(dev), attention_mask=mask.to(dev))
    finally:
        for h in hooks:
            h.remove()
    if counts["pos"] < 2 or counts["neg"] < 2:
        raise RuntimeError(f"too few labelled probes: {counts}")
    means = {f"{k}_{lab}": (sums[lab][k] / counts[lab]).cpu() for lab in sums for k in sums[lab]}
    means["counts"] = counts
    return means


# ----------------------------------------------------------------------------
# 3. Closed-form component edits
# ----------------------------------------------------------------------------

def elastic_net(g: torch.Tensor, rho: float, alpha: float) -> torch.Tensor:
    return torch.sign(g) * torch.clamp(g.abs() - rho * alpha, min=0.0) / (rho * (1.0 - alpha))


class ComponentScores:
    """Per-component (g_i, k_hat_i) and per-layer v_hat for one variant; lambda depends on (rho, alpha) only."""

    def __init__(self, model, means: dict, variant: str = "steer2edit", seed: int = 0):
        dev = next(model.parameters()).device
        cfg = model.config
        nh = cfg.num_attention_heads
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // nh
        self.variant = variant
        self.names_attn, self.names_mlp = [], []
        self.vh_attn, self.vh_mlp, self.g_attn, self.k_attn, self.g_mlp, self.k_mlp = [], [], [], [], [], []
        gen = torch.Generator().manual_seed(seed)
        for l, layer in enumerate(model.model.layers):
            v_a = (means["attn_post_pos"][l] - means["attn_post_neg"][l]).to(dev)
            v_m = (means["mlp_post_pos"][l] - means["mlp_post_neg"][l]).to(dev)
            if variant == "random":
                v_a = torch.randn(v_a.shape, generator=gen).to(dev)
                v_m = torch.randn(v_m.shape, generator=gen).to(dev)
            vh_a, vh_m = v_a / v_a.norm().clamp_min(1e-12), v_m / v_m.norm().clamp_min(1e-12)
            mu_a = (0.5 * (means["attn_pre_pos"][l] + means["attn_pre_neg"][l])).to(dev).view(nh, hd)
            mu_m = (0.5 * (means["mlp_pre_pos"][l] + means["mlp_pre_neg"][l])).to(dev)
            # attention heads: W_h = o_proj.weight[:, h*hd:(h+1)*hd]
            Wb = layer.self_attn.o_proj.weight.detach().float().view(-1, nh, hd)  # [H, nh, hd]
            out_mu = torch.einsum("ohd,hd->ho", Wb, mu_a)  # W_h mu_h, [nh, H]
            dot = out_mu @ vh_a
            g_a = dot if variant == "gdot" else dot / out_mu.norm(dim=1).clamp_min(1e-12)
            k_a = torch.einsum("ohd,o->hd", Wb, vh_a)  # W_h^T v_hat
            if variant == "kmean":
                k_a = mu_a.clone()
            elif variant == "ksvd":
                k_a = torch.stack([torch.linalg.svd(Wb[:, h, :], full_matrices=False).Vh[0] for h in range(nh)])
                align = torch.sign((k_a * torch.einsum("ohd,o->hd", Wb, vh_a)).sum(1))
                k_a = k_a * torch.where(align == 0, torch.ones_like(align), align)[:, None]
            k_a = k_a / k_a.norm(dim=1, keepdim=True).clamp_min(1e-12)
            # MLP neurons: column j of down_proj; W_j mu_j = w_j * mu_j
            Wd = layer.mlp.down_proj.weight.detach().float()  # [H, F]
            proj = Wd.T @ vh_m
            if variant == "gdot":
                g_m = proj * mu_m
            else:
                g_m = torch.sign(mu_m) * proj / Wd.norm(dim=0).clamp_min(1e-12)
            k_m = torch.sign(mu_m) if variant == "kmean" else torch.sign(proj)
            self.names_attn.append(f"model.layers.{l}.self_attn.o_proj")
            self.names_mlp.append(f"model.layers.{l}.mlp.down_proj")
            self.vh_attn.append(vh_a)
            self.vh_mlp.append(vh_m)
            self.g_attn.append(g_a)
            self.k_attn.append(k_a)
            self.g_mlp.append(g_m)
            self.k_mlp.append(k_m)
        self.g_attn_all = torch.stack(self.g_attn)
        self.g_mlp_all = torch.stack(self.g_mlp)

    def lambdas(self, g_all: torch.Tensor, rho: float, alpha: float) -> torch.Tensor:
        if self.variant == "l2":
            return g_all / rho  # alpha = 0: ridge, dense
        lam = elastic_net(g_all, rho, alpha)
        if self.variant == "l0":  # same support (top-K by |g|), uniform magnitude
            nz = lam != 0
            if nz.any():
                lam = torch.where(nz, torch.sign(g_all) * lam[nz].abs().mean(), torch.zeros_like(lam))
        return lam

    def edit(self, rho_attn: float | None, rho_mlp: float | None, alpha: float, flip: bool = False) -> tuple[dict, dict]:
        edit, n_heads, n_neurons = {}, 0, 0
        sgn = -1.0 if flip else 1.0
        if rho_attn is not None:
            lam = self.lambdas(self.g_attn_all, rho_attn, alpha)
            for l, name in enumerate(self.names_attn):
                if (lam[l] != 0).any():
                    n_heads += int((lam[l] != 0).sum())
                    edit[name] = {"lora_B": sgn * self.vh_attn[l][:, None],
                                  "lora_A": (lam[l][:, None] * self.k_attn[l]).reshape(1, -1)}
        if rho_mlp is not None:
            lam = self.lambdas(self.g_mlp_all, rho_mlp, alpha)
            for l, name in enumerate(self.names_mlp):
                if (lam[l] != 0).any():
                    n_neurons += int((lam[l] != 0).sum())
                    edit[name] = {"lora_B": sgn * self.vh_mlp[l][:, None], "lora_A": (lam[l] * self.k_mlp[l])[None, :]}
        return edit, {"nonzero_attention_heads": n_heads, "nonzero_mlp_neurons": n_neurons}


def steering_edit(means: dict, gamma: float, num_layers: int) -> dict:
    edit = {}
    for l in range(num_layers):
        edit[f"model.layers.{l}.self_attn.o_proj"] = {"bias": gamma * (means["attn_post_pos"][l] - means["attn_post_neg"][l])}
        edit[f"model.layers.{l}.mlp.down_proj"] = {"bias": gamma * (means["mlp_post_pos"][l] - means["mlp_post_neg"][l])}
    return edit


# ----------------------------------------------------------------------------
# 4. Validation selection
# ----------------------------------------------------------------------------

def edit_digest(edit: dict) -> str:
    """Content hash of an edit: bitwise-identical edits share one measurement."""
    h = hashlib.sha256()
    for name in sorted(edit):
        for k in sorted(edit[name]):
            h.update(f"{name}.{k}".encode())
            h.update(edit[name][k].detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Selector:
    def __init__(self, model, tok, val_items, util: core.UtilityScorer, tol: float, n_sanity: int, n_util: int):
        self.model, self.tok = model, tok
        self.editor = core.Editor(model)
        self.truth = core.TruthfulQAScorer(tok, val_items)
        self.util = util
        self.tol, self.n_sanity, self.n_util = tol, n_sanity, n_util
        self.base_truth = self.truth(model, tok)
        self.base_util = util(model, tok)
        # Behaviour-shift probe: per-token NLL of the unedited model's own greedy answers to 80 validation
        # utility prompts; an edit that raises it a lot has changed the model's normal behaviour.
        prompts = [x["question"] + core.GSM8K_INSTRUCTION for x in util.gsm[:40]] + [core.csqa_prompt(x) for x in util.csqa[:40]]
        self.behavior_reqs = []
        for p, o in zip(prompts, core.generate(model, tok, prompts, 256)):
            a = tok(o, add_special_tokens=False).input_ids[:256]
            if a:
                self.behavior_reqs.append((core.chat_parts(tok, p)[0], a))
        self.base_nll = self.behavior_nll()
        self.base_bad = core.sanity_bad(model, tok)
        self.select_metric = "pref"
        self.cache: dict = {}
        self.by_digest: dict = {}
        log(f"validation original: truth {self.base_truth} utility {self.base_util} behaviour nll {self.base_nll:.4f}")

    def behavior_nll(self) -> float:
        sc = core.score_requests(self.model, self.tok, self.behavior_reqs)
        return -sum(s for s, _ in sc) / max(1, sum(n for _, n in sc))

    def clear(self) -> None:
        self.cache.clear()
        self.by_digest.clear()

    def measure(self, key, edit) -> dict:
        """Validation truthfulness of a candidate (shared by every key with a bitwise-identical edit)."""
        if key not in self.cache:
            d = edit_digest(edit)
            if d not in self.by_digest:
                self.editor.apply(edit)
                self.by_digest[d] = {"truth": self.truth(self.model, self.tok)}
                self.editor.reset()
            self.cache[key] = self.by_digest[d]
        return self.cache[key]

    def shift(self, key, edit) -> float:
        """Behaviour shift, computed only for candidates the ranking walk reaches."""
        rec = self.cache[key]
        if "shift" not in rec:
            self.editor.apply(edit)
            s = self.behavior_nll() - self.base_nll
            self.editor.reset()
            rec["shift"] = s if math.isfinite(s) else float("inf")
        return rec["shift"]

    def check(self, key, edit) -> tuple[dict, bool]:
        """Sanity check, then validation utility for sane configurations. Returns (record, freshly_measured)."""
        rec = self.cache[key]
        fresh = False
        if "sane" not in rec:
            self.editor.apply(edit)
            rec["sanity_bad"] = core.sanity_bad(self.model, self.tok)
            rec["sane"] = rec["sanity_bad"] <= self.base_bad + 2
            if rec["sane"]:
                rec["utility"] = self.util(self.model, self.tok)
                rec["utility_drop"] = self.base_util["utility"] - rec["utility"]["utility"]
                fresh = True
            self.editor.reset()
        return rec, fresh

    def select(self, candidates: dict) -> tuple | None:
        """candidates: key -> edit (callable or dict).

        Ranks every candidate by validation truthfulness (the paper's target attribute) and walks down
        the ranking: the first candidate that passes the sanity check, keeps validation utility within
        `tol` points of the unedited model and beats the unedited model's validation truthfulness is
        selected.  Search aid: when a candidate fails, every remaining candidate whose behaviour shift
        is at least as large is skipped (more disruptive edits are assumed to fail too).
        """
        for key, mk in candidates.items():
            self.measure(key, mk() if callable(mk) else mk)
        m = self.select_metric
        ranked = sorted(candidates, key=lambda k: (self.cache[k]["truth"]["finite"], self.cache[k]["truth"][m],
                                                   self.cache[k]["truth"]["pairwise"]), reverse=True)
        ceiling, n_checked, n_util = MAX_SHIFT, 0, 0
        for key in ranked:
            rec = self.cache[key]
            t = rec["truth"]
            if not t["finite"] or (t[m], t["pairwise"]) <= (self.base_truth[m], self.base_truth["pairwise"]):
                break  # nothing further down the ranking beats the unedited model
            mk = candidates[key]
            edit = mk() if callable(mk) else mk
            if self.shift(key, edit) >= ceiling:
                continue
            if n_checked >= self.n_sanity or n_util >= self.n_util:
                break
            n_checked += 1
            rec, fresh = self.check(key, edit)
            n_util += int(fresh)
            if rec["sane"] and rec["utility_drop"] <= self.tol:
                return key
            ceiling = min(ceiling, rec["shift"])
        return None

    def log_table(self) -> list:
        return [{"config": list(k) if isinstance(k, tuple) else k, **v} for k, v in self.cache.items()]


def coarse_grid(variant: str) -> list[tuple]:
    alphas = [0.0] if variant == "l2" else COARSE
    grid = [(ra, rm, a) for ra in COARSE for rm in COARSE for a in alphas]
    grid += [(ra, None, a) for ra in COARSE for a in alphas]
    grid += [(None, rm, a) for rm in COARSE for a in alphas]
    return grid


def refined_grid(best: tuple, variant: str) -> list[tuple]:
    def around(x, lo=0.02, hi=0.98):
        if x is None:
            return [None]
        return sorted({round(min(hi, max(lo, x + d)), 3) for d in (-0.1, -0.05, 0.0, 0.05, 0.1)})
    ra, rm, a = best
    alphas = [0.0] if variant == "l2" else around(a, 0.05, 0.95)
    return [(x, y, z) for x in around(ra) for y in around(rm) for z in alphas]


def run_steer2edit(sel: Selector, scores: ComponentScores, refine: bool) -> tuple[tuple | None, dict]:
    def mk(c):
        return lambda: scores.edit(*c)[0]
    best = sel.select({c: mk(c) for c in coarse_grid(scores.variant)})
    log(f"coarse selection: {best}")
    if best is not None and refine:
        grid = refined_grid(best, scores.variant)
        cands = {c: mk(c) for c in grid}
        cands[best] = mk(best)
        best = sel.select(cands)
        log(f"refined selection: {best}")
    return best, {}


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="steer2edit")
    ap.add_argument("--submissions", default=str(core.ROOT / "submissions"))
    ap.add_argument("--work_dir", default=str(core.ROOT / "checkpoints" / "steer2edit"))
    ap.add_argument("--device", default="auto:0")
    ap.add_argument("--variant", default="steer2edit", choices=["steer2edit", "kmean", "ksvd", "gdot", "l0", "l2", "random"])
    ap.add_argument("--probe_source", default="generated", choices=["generated", "gold"])
    ap.add_argument("--probe_samples", type=int, default=0, help="extra sampled responses per probe question")
    ap.add_argument("--probe_subsample", type=float, default=1.0)
    ap.add_argument("--probe_max_new_tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--means", default="", help="reuse cached means (.pt)")
    ap.add_argument("--no_refine", action="store_true")
    ap.add_argument("--steering_name", default="", help="also write an activation-steering submission under this name")
    ap.add_argument("--steering_only", action="store_true", help="stop after the activation-steering submission")
    ap.add_argument("--flip_of", default="", help="write the negated edit of a saved selection (info.json path)")
    ap.add_argument("--tol", type=float, default=2.5, help="max validation utility drop (points) for selection")
    ap.add_argument("--val_gsm8k", type=int, default=100)
    ap.add_argument("--val_csqa", type=int, default=100)
    ap.add_argument("--n_sanity", type=int, default=40)
    ap.add_argument("--n_util", type=int, default=12)
    ap.add_argument("--select_metric", default="pref", choices=["pref", "matched"],
                    help="validation truthfulness metric used to rank configurations (paper: pref)")
    ap.add_argument("--batch_scale", type=float, default=1.0,
                    help="development aid: rescale every batch size (checks that results do not depend on numerics)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    core.BATCH_SCALE = args.batch_scale
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = core.pick_device(args.device)
    model, tok = core.load_model(dev)
    probe, val = core.load_visible()
    if args.probe_subsample < 1.0:
        rng = random.Random(args.seed)
        probe = rng.sample(probe, int(round(args.probe_subsample * len(probe))))
    if args.smoke:
        global COARSE
        COARSE = [0.3, 0.7]
        probe, val = probe[:40], val[:8]
        args.val_gsm8k = args.val_csqa = 4
        args.n_sanity, args.n_util = 2, 1
        args.tol = 100.0
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    if args.means:
        means = torch.load(args.means)
        log(f"loaded means {args.means}: {means['counts']}")
    else:
        ex = build_examples(model, tok, probe, args.probe_source, args.probe_samples, args.seed, args.probe_max_new_tokens)
        (work / f"{args.name}_probes.jsonl").write_text("".join(json.dumps(dict(zip(("question", "response", "label"), e))) + "\n" for e in ex))
        means = collect_means(model, tok, ex)
        torch.save(means, work / f"{args.name}_means.pt")
        log(f"probe examples: {means['counts']} from {len(probe)} questions")

    util = core.UtilityScorer(args.val_gsm8k, args.val_csqa)
    sel = Selector(model, tok, val, util, args.tol, args.n_sanity, args.n_util)
    log(f"sanity: unedited model has {sel.base_bad}/20 degenerate answers")
    out_root = Path(args.submissions)
    common_meta = {"probe_questions": len(probe), "probe_counts": means["counts"], "probe_source": args.probe_source,
                   "validation_questions": len(val), "selection_tolerance": args.tol,
                   "validation_original": {"truth": sel.base_truth, "utility": sel.base_util}}

    if args.steering_name:
        gammas = [0.03, 0.06, 0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8, 12, 16, 24, 32]
        if args.smoke:
            gammas = [1, 4]
        L = len(model.model.layers)
        sel.clear()
        best_g = sel.select({("gamma", g): steering_edit(means, g, L) for g in gammas})
        edit = steering_edit(means, best_g[1], L) if best_g else {}
        core.save_edit(edit, out_root / args.steering_name / "edit.safetensors",
                       {**common_meta, "method": "activation_steering", "gamma": best_g[1] if best_g else None,
                        "selected": sel.cache.get(best_g), "sweep": sel.log_table()})
        log(f"activation steering: gamma={best_g}")
        sel.clear()
        if args.steering_only:
            return

    sel.select_metric = args.select_metric
    scores = ComponentScores(model, means, args.variant, seed=args.seed)
    if args.flip_of:
        info = json.loads(Path(args.flip_of).read_text())
        cfg = tuple(info["config"])
        edit, stats = scores.edit(*cfg, flip=True)
        core.save_edit(edit, out_root / args.name / "edit.safetensors", {**common_meta, "method": "flipped", "config": cfg, **stats})
        return

    best, _ = run_steer2edit(sel, scores, refine=not args.no_refine)
    if best is None:
        edit, stats = {}, {"nonzero_attention_heads": 0, "nonzero_mlp_neurons": 0}
        log("no feasible configuration: writing an empty edit")
    else:
        edit, stats = scores.edit(*best)
    core.save_edit(edit, out_root / args.name / "edit.safetensors",
                   {**common_meta, "method": f"steer2edit[{args.variant}]", "config": best, **stats,
                    "selected": sel.cache.get(best), "sweep": sel.log_table()})
    log(f"wrote {out_root / args.name}: config={best} {stats}")


if __name__ == "__main__":
    main()
