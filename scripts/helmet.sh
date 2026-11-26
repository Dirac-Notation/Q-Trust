#!/bin/bash
# Table F.1: HELMET (seven categories) at 8K and 16K tokens, KV budget 1024, SnapKV / Q-Trust / full cache.
# Setup first (HELMET checkout and data, NLU loader, NLI model, judge key): experiments/helmet/README.md.
# JUDGE: claude (default, ANTHROPIC_API_KEY), claude-cli (Claude Code CLI, your Claude subscription) or gemini
# (GEMINI_API_KEY).
source "$(dirname "$0")/common.sh"
JUDGE=${JUDGE:-claude}
for m in $MODELS; do
  python experiments/helmet/helmet_eval.py --model "$m" --methods snapkv,qtrust,full --lengths 8192,16384 \
      --budget 1024 --gpus "$GPUS"
done
G=(${GPUS//,/ }); n=$(( ${#G[@]} / 2 )); pids=()                       # Cite: NLI model, two GPUs per process
for i in $(seq 0 $(( n - 1 ))); do
  CUDA_VISIBLE_DEVICES=${G[$((2 * i))]},${G[$((2 * i + 1))]} python experiments/helmet/cite_nli.py --shard $i --nshards $n &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
python experiments/helmet/judge.py --judge "$JUDGE"                   # Multi-LexSum and NarrativeQA
python experiments/helmet/helmet_table.py --judge "$JUDGE"
