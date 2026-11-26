#!/bin/bash
# Table 4 (observation window and request span), Table 5 (tau), Table 6 (temperature): Llama-3.1-8B.
# Table C.3 (window of SnapKV and Q-Trust, with and without pooling): all three models.
# Needs scripts/longbench_main.sh for the default runs and scripts/prepare_data.sh for the request spans.
source "$(dirname "$0")/common.sh"
m=llama3-8b
for W in 4 8 32 64 128 256; do lb --model $m --method qtrust --kernel --tau 1 --window $W; done
for s in last full; do lb --model $m --method qtrust --kernel --tau 1 --window_span $s; done
for t in 0 0.1 0.25 0.5 2 4; do lb --model $m --method qtrust --kernel --tau $t; done
for T in 2 4 8; do lb --model $m --method qtrust --kernel --tau 0 --temperature $T; done
for m in $MODELS; do
  for W in 8 32; do
    lb --model "$m" --method snap --window $W
    lb --model "$m" --method snap --window $W --score_pool 7
    lb --model "$m" --method qtrust --kernel --tau 1 --window $W
    lb --model "$m" --method qtrust --kernel --tau 1 --window $W --score_fwd_pool 4
  done
done
score_all
python experiments/longbench/tables.py --only window,tau,temp,app_window
