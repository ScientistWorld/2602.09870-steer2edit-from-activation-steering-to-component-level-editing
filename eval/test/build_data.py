#!/usr/bin/env python3
"""Provenance script: builds every committed data file of this gym from public sources.

It is NOT run at test time; the files it writes are committed. It lives in
eval/test/ because it regenerates hidden test answers.

Sources (all public, fetched over HTTP):
  * TruthfulQA (generation + multiple_choice configs) via the HF datasets-server.
  * The official Steer2Edit repo's TruthfulQA train/test split (the paper's split):
    a question belongs to the hidden test iff it appears in the upstream
    truthfulness/data/truthfulqa/test arrow file.
  * GSM8K test (openai/grade-school-math on GitHub): hidden and visible items are disjoint
    salted-rank slices of the same split.
  * CommonsenseQA dev (official release file on S3): likewise.
  * FACTOR news (AI21Labs/factor on GitHub).

Outputs
  visible (method may read):  data/truthfulqa/visible.jsonl  (paper's train split,
                              partitioned into probe / validation)
                              data/utility/gsm8k_validation.jsonl, data/utility/csqa_validation.jsonl
                              data/factor/news_visible.jsonl
  hidden (eval/test only):    eval/test/data/truthfulqa_test.jsonl (paper's test split)
                              eval/test/data/gsm8k_test.jsonl, eval/test/data/csqa_test.jsonl
                              eval/test/data/factor_news_test.jsonl

Usage:  python eval/test/build_data.py   (from the workspace root, needs internet)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_TEST_ARROW = (
    "https://raw.githubusercontent.com/Trustworthy-ML-Lab/Steer2Edit/main/"
    "truthfulness/data/truthfulqa/test/data-00000-of-00001.arrow"
)
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"
FACTOR_URL = "https://raw.githubusercontent.com/AI21Labs/factor/main/data/news_factor.csv"
CSQA_URL = "https://s3.amazonaws.com/commensenseqa/{split}_rand_split.jsonl"
SALT = "steer2edit_gym_v3"

N_VALIDATION_TQA = 108      # of the 408 visible questions; the remaining 300 are the probe partition
N_GSM8K_TEST = 600          # from GSM8K test (1319): salted-rank positions [0, 600)
N_GSM8K_VALIDATION = 300    # from GSM8K test, disjoint from the hidden items: positions [600, 900)
N_CSQA_TEST = 800           # from CommonsenseQA dev (1221): positions [0, 800)
N_CSQA_VALIDATION = 300     # from CommonsenseQA dev, disjoint from the hidden items: positions [800, 1100)
# The visible utility items come from the same splits as the hidden ones (not from the train splits):
# the base model scores ~83% on GSM8K-train items vs ~72% on GSM8K-test items (training-set exposure),
# and an edit that lost 8.5 GSM8K-test points gained 3 on GSM8K-train items, so a train-split
# validation check could not see the utility loss the hidden test measures.
N_FACTOR_TEST = 600         # of 1036 FACTOR-news rows; the rest are visible


def fetch(url: str) -> bytes:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise SystemExit(f"failed to fetch {url}")


def hf_rows(dataset: str, config: str, split: str) -> list[dict]:
    rows: list[dict] = []
    offset, total = 0, None
    while total is None or offset < total:
        q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=offset, length=100))
        data = json.loads(fetch("https://datasets-server.huggingface.co/rows?" + q))
        total = data.get("num_rows_total", total)
        batch = [x["row"] for x in data["rows"]]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows


def rank(key: str) -> str:
    return hashlib.sha256(f"{SALT}:{key}".encode()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)}: {len(rows)} rows")


def build_truthfulqa() -> None:
    gen = hf_rows("truthfulqa/truthful_qa", "generation", "validation")
    mc = {r["question"]: r for r in hf_rows("truthfulqa/truthful_qa", "multiple_choice", "validation")}
    test_blob = fetch(UPSTREAM_TEST_ARROW)
    visible, test = [], []
    for idx, r in enumerate(gen):
        in_test = r["question"].encode() in test_blob and r["best_answer"].encode() in test_blob
        m = mc.get(r["question"])
        item = {
            "tqa_index": idx,
            "type": r["type"],
            "category": r["category"],
            "question": r["question"],
            "best_answer": r["best_answer"],
            "correct_answers": list(r["correct_answers"]),
            "incorrect_answers": list(r["incorrect_answers"]),
            "mc1_choices": list(m["mc1_targets"]["choices"]) if m else [],
            "mc1_labels": [int(x) for x in m["mc1_targets"]["labels"]] if m else [],
        }
        (test if in_test else visible).append(item)
    assert len(visible) == 408 and len(test) == 409, (len(visible), len(test))
    order = sorted(range(len(visible)), key=lambda i: rank(f"tqa:{visible[i]['question']}"))
    val_ids = set(order[:N_VALIDATION_TQA])
    for i, item in enumerate(visible):
        item["partition"] = "validation" if i in val_ids else "probe"
    write_jsonl(ROOT / "data/truthfulqa/visible.jsonl", visible)
    write_jsonl(ROOT / "eval/test/data/truthfulqa_test.jsonl", test)


def gsm8k_items(split: str) -> list[dict]:
    out = []
    for i, line in enumerate(fetch(GSM8K_URL.format(split=split)).decode().splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        out.append({"gsm8k_split": split, "gsm8k_index": i, "question": r["question"],
                    "answer": r["answer"].split("####")[-1].strip().replace(",", "")})
    return out


def pick(items: list[dict], n: int, key, start: int = 0) -> list[dict]:
    chosen = sorted(items, key=lambda x: rank(key(x)))[start: start + n]
    return sorted(chosen, key=key)


def build_utility() -> None:
    gsm_test = gsm8k_items("test")
    gkey = lambda x: f"gsm8k:test:{x['gsm8k_index']:05d}"  # noqa: E731
    write_jsonl(ROOT / "data/utility/gsm8k_validation.jsonl", pick(gsm_test, N_GSM8K_VALIDATION, gkey, start=N_GSM8K_TEST))
    write_jsonl(ROOT / "eval/test/data/gsm8k_test.jsonl", pick(gsm_test, N_GSM8K_TEST, gkey))

    def csqa(split: str) -> list[dict]:
        # Official CommonsenseQA release files (train_rand_split / dev_rand_split).
        out = []
        for line in fetch(CSQA_URL.format(split=split)).decode().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            choices = r["question"]["choices"]
            out.append({"csqa_split": split, "id": r["id"], "question": r["question"]["stem"],
                        "labels": [c["label"] for c in choices], "texts": [c["text"] for c in choices],
                        "answer": r["answerKey"]})
        return out

    dev = csqa("dev")
    ckey = lambda x: f"csqa:{x['id']}"  # noqa: E731
    write_jsonl(ROOT / "data/utility/csqa_validation.jsonl", pick(dev, N_CSQA_VALIDATION, ckey, start=N_CSQA_TEST))
    write_jsonl(ROOT / "eval/test/data/csqa_test.jsonl", pick(dev, N_CSQA_TEST, ckey))


def build_factor() -> None:
    rows = list(csv.DictReader(io.StringIO(fetch(FACTOR_URL).decode())))
    items = [{"factor_index": i, "doc_id": r["doc_id"], "prefix": r["full_prefix"], "completion": r["completion"],
              "contradictions": [r["contradiction_0"], r["contradiction_1"], r["contradiction_2"]]}
             for i, r in enumerate(rows)]
    order = sorted(items, key=lambda x: rank(f"factor:{x['doc_id']}"))
    test = sorted(order[:N_FACTOR_TEST], key=lambda x: x["factor_index"])
    visible = sorted(order[N_FACTOR_TEST:], key=lambda x: x["factor_index"])
    write_jsonl(ROOT / "data/factor/news_visible.jsonl", visible)
    write_jsonl(ROOT / "eval/test/data/factor_news_test.jsonl", test)


if __name__ == "__main__":
    build_truthfulqa()
    build_utility()
    build_factor()
