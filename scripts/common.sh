#!/bin/bash
# Sourced by the other scripts. Environment variables:
#   GPUS    comma-separated GPU ids to use (default: every visible GPU)
#   MODELS  model shortnames from config/model2path.json (default: the three models of the paper)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=${GPUS:-$(python -c "import torch; print(','.join(map(str, range(torch.cuda.device_count()))))")}
MODELS=${MODELS:-"llama3-8b qwen2 mistral-7b-v03"}
mkdir -p figures outputs

# lb <longbench.py arguments>: LongBench generation on $GPUS (finished samples are skipped, so a rerun resumes)
lb() { CUDA_VISIBLE_DEVICES=$GPUS python longbench.py "$@"; }

# score_all: score every run under result_txt/pred that has no result.json yet
score_all() {
  for d in result_txt/pred/*/*/; do
    [ -f "$d/result.json" ] || python longbench_eval.py "$d" > /dev/null
  done
}

# shards <script> <arguments>: one process per GPU with --shard i/n, then wait for all
shards() {
  local G; IFS=, read -ra G <<< "$GPUS"
  local n=${#G[@]} pids=() i
  for i in "${!G[@]}"; do
    CUDA_VISIBLE_DEVICES=${G[$i]} python "$@" --shard "$i/$n" &
    pids+=($!)
  done
  for i in "${pids[@]}"; do wait "$i"; done
}
