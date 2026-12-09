#!/bin/bash
# Data shared by the experiments: LongBench, the request spans (Table 4), the prompt layouts (Table D.2) and the
# TriAttention calibration statistics (Table 2).
source "$(dirname "$0")/common.sh"
python datasets/make_longbench_dataset.py                       # -> datasets/longbench/<task>.jsonl
python experiments/longbench/make_request_spans.py              # -> datasets/longbench_spans/<task>.jsonl
python experiments/longbench/make_layouts.py --check_model llama3-8b   # -> datasets/longbench_layouts/<layout>/
for m in $MODELS; do
  CUDA_VISIBLE_DEVICES=${GPUS%%,*} python experiments/longbench/calibrate_triattention.py --model "$m" \
      --out "runs/triattention_stats/${m}_synth_stats.pt"
done
