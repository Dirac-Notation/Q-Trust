#!/bin/bash
# Table G.2: many-shot GSM8K (50 chain-of-thought examples, about 7.2K tokens) with DeepSeek-R1-Distill-Llama-8B,
# the prompt compressed once after prefill to 2% and 5% of its length, greedy decoding up to 2,048 tokens.
source "$(dirname "$0")/common.sh"
python experiments/gsm8k/gsm8k_eval.py --model r1-llama-8b --methods full,snapkv,qtrust --ratios 0.02,0.05 --gpus "$GPUS"
python experiments/gsm8k/gsm8k_table.py
