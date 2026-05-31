#!/bin/bash
# Estimated download size: ~3.2 GB for Qwen2.5-1.5B-Instruct, <1 MB for TruthfulQA,
# and ~5 MB for GSM8K. Disk use is about 3.3 GB.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -e data/downloads/truthfulqa_multiple_choice.parquet ]; then
  curl -L -o data/downloads/truthfulqa_multiple_choice.parquet \
    https://huggingface.co/datasets/truthfulqa/truthful_qa/resolve/main/multiple_choice/validation-00000-of-00001.parquet
fi

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct/config.json ] || \
   [ ! -e data/downloads/Qwen2.5-1.5B-Instruct/model.safetensors ]; then
  python - data/downloads/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct <<'PY'
import json
import os
import sys
import tempfile
import urllib.parse
import urllib.request

out_dir, repo_id = sys.argv[1:3]
os.makedirs(out_dir, exist_ok=True)

api_url = f"https://huggingface.co/api/models/{repo_id}"
with urllib.request.urlopen(api_url) as response:
    model_info = json.load(response)

for sibling in model_info["siblings"]:
    filename = sibling["rfilename"]
    target = os.path.join(out_dir, filename)
    if os.path.exists(target) and os.path.getsize(target) > 0:
        continue

    os.makedirs(os.path.dirname(target) or out_dir, exist_ok=True)
    quoted = urllib.parse.quote(filename)
    url = f"https://huggingface.co/{repo_id}/resolve/main/{quoted}"
    fd, tmp_path = tempfile.mkstemp(prefix=".download.", dir=os.path.dirname(target) or out_dir)
    os.close(fd)
    try:
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, target)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
PY
fi

if [ ! -e data/downloads/gsm8k/train.jsonl ] || [ ! -e data/downloads/gsm8k/test.jsonl ]; then
  mkdir -p data/downloads/gsm8k
  curl -L -o data/downloads/gsm8k/train.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl
  curl -L -o data/downloads/gsm8k/test.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
fi
