#!/bin/bash
# Fetches the only external artifact not committed to git: the base model weights (~3.1 GB).
# All task data (visible TruthfulQA split, utility validation items, FACTOR-news visible rows)
# is committed under data/; hidden test data is committed under eval/test/data/.
# Provenance of every data file: eval/test/build_data.py.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads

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
    url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(filename)}"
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
