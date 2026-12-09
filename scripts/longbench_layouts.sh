#!/bin/bash
# Table D.2: the six LongBench QA tasks in two other prompt layouts (Llama-3.1-8B, budget 128).
# Needs scripts/prepare_data.sh (datasets/longbench_layouts) and the original-layout runs of scripts/longbench_main.sh.
source "$(dirname "$0")/common.sh"
for L in instruction_last question_first; do
  D=datasets/longbench_layouts/$L
  lb --model llama3-8b --longbench_dir $D --method full
  lb --model llama3-8b --longbench_dir $D --method snap --window 16
  lb --model llama3-8b --longbench_dir $D --method qtrust --kernel --tau 1
done
score_all
python experiments/longbench/tables.py --only app_layout
