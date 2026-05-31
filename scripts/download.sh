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

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi

if [ ! -e data/downloads/gsm8k ]; then
  mkdir -p data/downloads/gsm8k
  curl -L -o data/downloads/gsm8k/train.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl
  curl -L -o data/downloads/gsm8k/test.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
fi
