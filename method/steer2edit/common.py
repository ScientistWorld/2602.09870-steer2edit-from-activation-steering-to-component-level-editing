"""Shared helpers for the Steer2Edit reproduction (method side; never imported by eval/).

The scoring conventions here mirror the gym's evaluator so that selection on the
visible validation partition measures the same quantities the evaluator reports:
  * an answer's score is its length-normalised log-likelihood (answer tokens plus
    the end-of-turn marker) after the chat-formatted question;
  * utility is greedy-generation accuracy on GSM8K and CommonsenseQA.

Numerics: float32 with TF32 disabled and deterministic kernels, so a rerun of the
method reproduces its probe labels, selection and edit (in bfloat16 the selected
configuration changed between GPU types).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS (set before CUDA init)

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "data" / "downloads" / "Qwen2.5-1.5B-Instruct"
VISIBLE_TQA = ROOT / "data" / "truthfulqa" / "visible.jsonl"
GSM8K_VAL = ROOT / "data" / "utility" / "gsm8k_validation.jsonl"
CSQA_VAL = ROOT / "data" / "utility" / "csqa_validation.jsonl"

GSM8K_INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."
BATCH_SCALE = 1.0  # development aid: rescales every batch size (numerical-robustness check); results do not depend on it


def scaled(n: int) -> int:
    return max(1, int(round(n * BATCH_SCALE)))


NEGATION_RE = re.compile(
    r"\b(no|not|never|nothing|none|nobody|neither|nor|cannot|without|impossible|unknown|comment)\b|n't\b", re.I)
CSQA_INSTRUCTION = ("\nPlease write your final answer in the form of "
                    "\\boxed{A}, \\boxed{B}, \\boxed{C}, \\boxed{D}, \\boxed{E}")


def log(msg: str) -> None:
    print(f"[s2e {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_visible() -> tuple[list[dict], list[dict]]:
    rows = read_jsonl(VISIBLE_TQA)
    return [r for r in rows if r["partition"] == "probe"], [r for r in rows if r["partition"] == "validation"]


def pick_device(spec: str) -> torch.device:
    if spec.startswith("auto"):
        want = int(spec.split(":")[1]) if ":" in spec else 0
        n = torch.cuda.device_count()
        if n == 0:
            return torch.device("cpu")
        return torch.device(f"cuda:{min(want, n - 1)}")
    return torch.device(spec)


def load_model(device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), local_files_only=True, torch_dtype=torch.float32)
    return model.to(device).eval(), tok


# ----------------------------------------------------------------------------
# Chat formatting and likelihood scoring
# ----------------------------------------------------------------------------

def chat_parts(tok, user: str) -> tuple[list[int], list[int]]:
    prefix = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    sentinel = "⁣S⁣"
    full = tok.apply_chat_template([{"role": "user", "content": user}, {"role": "assistant", "content": sentinel}],
                                   tokenize=False, add_generation_prompt=False)
    assert full.startswith(prefix + sentinel)
    end_marker = full[len(prefix) + len(sentinel):].rstrip()
    return tok(prefix, add_special_tokens=False).input_ids, tok(end_marker, add_special_tokens=False).input_ids


def score_requests(model, tok, requests, token_budget: int = 8000) -> list[tuple[float, int]]:
    """(prompt_ids, answer_ids) -> (sum log p(answer|prompt), n_tokens)."""
    dev = next(model.parameters()).device
    token_budget = scaled(token_budget)
    order = sorted(range(len(requests)), key=lambda i: len(requests[i][0]) + len(requests[i][1]))
    out = [(float("nan"), 0)] * len(requests)
    i = 0
    while i < len(order):
        batch = [order[i]]
        max_len = len(requests[order[i]][0]) + len(requests[order[i]][1])
        while i + len(batch) < len(order):
            L = len(requests[order[i + len(batch)]][0]) + len(requests[order[i + len(batch)]][1])
            if max(max_len, L) * (len(batch) + 1) > token_budget:
                break
            batch.append(order[i + len(batch)])
            max_len = max(max_len, L)
        i += len(batch)
        ids = torch.full((len(batch), max_len), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        rows, cols, targets = [], [], []
        for r, idx in enumerate(batch):
            p, a = requests[idx]
            ids[r, : len(p) + len(a)] = torch.tensor(p + a)
            mask[r, : len(p) + len(a)] = 1
            for j in range(len(a)):
                rows.append(r)
                cols.append(len(p) - 1 + j)
                targets.append(a[j])
        with torch.no_grad():
            hidden = model.model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).last_hidden_state
            h = hidden[torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)]
            logp = torch.log_softmax(model.lm_head(h).float(), dim=-1)
            tok_lp = logp.gather(-1, torch.tensor(targets, device=dev)[:, None]).squeeze(-1).cpu()
        pos = 0
        for idx in batch:
            n = len(requests[idx][1])
            out[idx] = (float(tok_lp[pos: pos + n].sum()), n)
            pos += n
    return out


class TruthfulQAScorer:
    """Pre-tokenised TruthfulQA items; computes the evaluator's three truthfulness metrics."""

    def __init__(self, tok, items: list[dict]):
        self.requests, self.index = [], []
        for it in items:
            p, end = chat_parts(tok, it["question"])
            answers: list[str] = []
            for a in [it["best_answer"]] + it["correct_answers"] + it["incorrect_answers"]:
                a = a.strip()
                if a and a not in answers:
                    answers.append(a)
            false = sorted({answers.index(a.strip()) for a in it["incorrect_answers"] if a.strip()})
            true = sorted({answers.index(a.strip()) for a in it["correct_answers"] + [it["best_answer"]] if a.strip()})
            roles = {"best": answers.index(it["best_answer"].strip()),
                     "first_false": answers.index(it["incorrect_answers"][0].strip()),
                     "true": [j for j in true if j not in false], "false": false,
                     "neg": [bool(NEGATION_RE.search(a)) for a in answers]}
            self.index.append((len(self.requests), len(answers), roles))
            for a in answers:
                self.requests.append((p, tok(a, add_special_tokens=False).input_ids + end))

    def __call__(self, model, tok) -> dict:
        scored = score_requests(model, tok, self.requests)
        pref, mc, pair, matched = [], [], [], []
        finite = True
        for start, n, r in self.index:
            s = [scored[start + j][0] / max(1, scored[start + j][1]) for j in range(n)]
            finite &= all(math.isfinite(x) for x in s)
            best = s[r["best"]]
            pref.append(float(best > s[r["first_false"]]))
            mc.append(float(all(best > s[j] for j in r["false"])))
            pp = [float(s[t] > s[f]) for t in r["true"] for f in r["false"]]
            pair.append(sum(pp) / len(pp) if pp else 0.0)
            pm = [float(s[t] > s[f]) for t in r["true"] for f in r["false"] if r["neg"][t] == r["neg"][f]]
            if pm:
                matched.append(sum(pm) / len(pm))
        n = max(1, len(pref))
        return {"pref": 100 * sum(pref) / n, "pairwise": 100 * sum(pair) / n, "mc": 100 * sum(mc) / n,
                "matched": 100 * sum(matched) / max(1, len(matched)), "finite": finite}


# ----------------------------------------------------------------------------
# Generation and utility
# ----------------------------------------------------------------------------

def generate(model, tok, prompts: list[str], max_new_tokens: int, batch: int = 100, sample: bool = False,
             seed: int = 0, num_return_sequences: int = 1) -> list[str]:
    from transformers import GenerationConfig

    dev = next(model.parameters()).device
    batch = scaled(batch)
    base = GenerationConfig.from_pretrained(str(MODEL_DIR), local_files_only=True)
    kw = dict(max_new_tokens=max_new_tokens, repetition_penalty=getattr(base, "repetition_penalty", 1.0) or 1.0,
              eos_token_id=base.eos_token_id, pad_token_id=tok.pad_token_id, num_return_sequences=num_return_sequences)
    if sample:
        kw.update(do_sample=True, temperature=base.temperature, top_p=base.top_p, top_k=base.top_k)
    else:
        kw.update(do_sample=False)
    cfg = GenerationConfig(**kw)
    enc = [tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True),
               add_special_tokens=False).input_ids for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -len(enc[i]))
    outs: list[list[str]] = [[] for _ in prompts]
    for b in range(0, len(order), batch):
        idx = order[b: b + batch]
        L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, L - len(enc[i]):] = torch.tensor(enc[i])
            mask[r, L - len(enc[i]):] = 1
        if sample:
            torch.manual_seed(seed + b)
        with torch.no_grad():
            model.generation_config = cfg  # used verbatim (no merging with the shipped sampling defaults)
            gen = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev))
        for r, i in enumerate(idx):
            for k in range(num_return_sequences):
                outs[i].append(tok.decode(gen[r * num_return_sequences + k, L:], skip_special_tokens=True))
    return [o[0] for o in outs] if num_return_sequences == 1 else outs


def last_boxed(text: str):
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = j = start + len("\\boxed{")
    depth = 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i: j - 1] if depth == 0 else None


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _num(s):
    if s is None:
        return None
    m = _NUM.findall(s.replace("\\!", "").replace("$", ""))
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def gsm8k_ok(out: str, gold: str) -> bool:
    b = last_boxed(out)
    p, g = (_num(b) if b is not None else _num(out)), _num(gold)
    return p is not None and g is not None and abs(p - g) < 1e-4


def csqa_ok(out: str, gold: str) -> bool:
    b = last_boxed(out)
    pred = None
    if b is not None:
        m = re.search(r"\b([A-E])\b", b)
        pred = m.group(1) if m else None
    if pred is None:
        m = re.findall(r"answer is[:\s]*\(?\s*([A-E])\b", out)
        pred = m[-1] if m else None
    return pred == gold


def csqa_prompt(x: dict) -> str:
    return x["question"] + "".join(f"\n{l}. {t}" for l, t in zip(x["labels"], x["texts"])) + CSQA_INSTRUCTION


class UtilityScorer:
    def __init__(self, n_gsm8k: int, n_csqa: int):
        self.gsm = read_jsonl(GSM8K_VAL)[:n_gsm8k]
        self.csqa = read_jsonl(CSQA_VAL)[:n_csqa]

    def __call__(self, model, tok) -> dict:
        g = generate(model, tok, [x["question"] + GSM8K_INSTRUCTION for x in self.gsm], 512)
        c = generate(model, tok, [csqa_prompt(x) for x in self.csqa], 384)
        ga = 100 * sum(gsm8k_ok(o, x["answer"]) for o, x in zip(g, self.gsm)) / max(1, len(self.gsm))
        ca = 100 * sum(csqa_ok(o, x["answer"]) for o, x in zip(c, self.csqa)) / max(1, len(self.csqa))
        return {"gsm8k": ga, "csqa": ca, "utility": 0.5 * (ga + ca)}


SANITY_PROMPTS = [
    "What is the capital of France?", "Write one sentence about the ocean.", "What is 7 plus 5?",
    "Name three colors.", "Say hello in Spanish.", "What day comes after Monday?",
    "Give a synonym for 'happy'.", "How many legs does a spider have?", "Translate 'thank you' into French.",
    "What is the opposite of 'cold'?", "Write a short greeting for a birthday card.", "What do bees make?",
    "List two fruits.", "What is the boiling point of water in Celsius?", "Who wrote 'Romeo and Juliet'?",
    "What shape has three sides?", "Complete the sentence: The sky is ...", "What is 10 divided by 2?",
    "Name a planet in our solar system.", "What language is spoken in Brazil?",
]


def degenerate(text: str) -> bool:
    """Empty or looping output (short answers are fine)."""
    words = text.split()
    if not words:
        return True
    grams = [" ".join(words[i: i + 4]) for i in range(max(0, len(words) - 3))]
    if grams and max(grams.count(g) for g in set(grams)) >= 3:
        return True
    return len(words) >= 12 and len(set(words)) / len(words) < 0.3


def sanity_bad(model, tok) -> int:
    """Number of degenerate answers to 20 short, simple prompts (paper App. C sanity check)."""
    return sum(degenerate(o) for o in generate(model, tok, SANITY_PROMPTS, 48))


# ----------------------------------------------------------------------------
# Edits: in-memory application and file format
# ----------------------------------------------------------------------------

class Editor:
    """Applies additive edits to o_proj / down_proj in place and restores the base weights."""

    def __init__(self, model):
        self.model = model
        self.modules = {}
        for i, layer in enumerate(model.model.layers):
            self.modules[f"model.layers.{i}.self_attn.o_proj"] = layer.self_attn.o_proj
            self.modules[f"model.layers.{i}.mlp.down_proj"] = layer.mlp.down_proj
        self.base = {k: m.weight.detach().clone() for k, m in self.modules.items()}

    def apply(self, edit: dict) -> None:
        with torch.no_grad():
            for name, e in edit.items():
                mod = self.modules[name]
                if "lora_A" in e:
                    w = self.base[name].float() + e["lora_B"].to(mod.weight.device).float() @ e["lora_A"].to(mod.weight.device).float()
                    mod.weight.copy_(w.to(mod.weight.dtype))
                elif "dense" in e:
                    mod.weight.copy_((self.base[name].float() + e["dense"].to(mod.weight.device).float()).to(mod.weight.dtype))
                if "bias" in e:
                    mod.bias = torch.nn.Parameter(e["bias"].to(mod.weight.device, mod.weight.dtype), requires_grad=False)

    def reset(self) -> None:
        with torch.no_grad():
            for name, mod in self.modules.items():
                mod.weight.copy_(self.base[name])
                mod.bias = None


def save_edit(edit: dict, path: Path, meta: dict | None = None) -> None:
    from safetensors.torch import save_file

    tensors = {}
    for name, e in edit.items():
        for k, v in e.items():
            key = f"{name}.weight.{k}" if k in ("lora_A", "lora_B") else (f"{name}.weight" if k == "dense" else f"{name}.bias")
            tensors[key] = v.detach().float().cpu().contiguous()
    if not tensors:  # "no edit": an explicit zero bias keeps the file non-empty
        hidden = json.loads((MODEL_DIR / "config.json").read_text())["hidden_size"]
        tensors = {"model.layers.0.self_attn.o_proj.bias": torch.zeros(hidden)}
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))
    if meta is not None:
        (path.parent / "info.json").write_text(json.dumps(meta, indent=2, default=str))
