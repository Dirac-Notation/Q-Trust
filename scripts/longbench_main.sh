#!/bin/bash
# Table 2 (Llama-3.1-8B), Table B.1 (Qwen2.5-7B, Mistral-7B-v0.3), Table C.1, Figure 3 and Figure B.1 (budgets).
# Budgets 128 to 1024 for all models and up to 4096 for Llama-3.1-8B; every method with and without pooling.
# GPUs per model instance on 24 GB cards: 1 at budgets 128 and 256, 2 from 512 on and for KVzip.
source "$(dirname "$0")/common.sh"
for m in $MODELS; do
  lb --model "$m" --method full
  BUDGETS="128 256 512 1024"; [ "$m" = llama3-8b ] && BUDGETS="$BUDGETS 2048 4096"
  for B in $BUDGETS; do
    G=1; [ "$B" -ge 512 ] && G=2
    lb --model "$m" --budget $B --method snap --window 32768 --gpus_per_model $G      # H2O
    lb --model "$m" --budget $B --method snap --window 1 --gpus_per_model $G          # TOVA
    lb --model "$m" --budget $B --method snap --window 16 --gpus_per_model $G         # SnapKV
    lb --model "$m" --budget $B --method snap --window 16 --score_pool 7 --gpus_per_model $G   # SnapKV + pooling
    lb --model "$m" --budget $B --method qtrust --kernel --tau 1 --gpus_per_model $G  # Q-Trust
    lb --model "$m" --budget $B --method qtrust --kernel --tau 1 --score_fwd_pool 4 --gpus_per_model $G   # Q-Trust + pooling
  done
  lb --model "$m" --method snap --window 32                                         # SnapKV (W=32)
  lb --model "$m" --method snap --window 32 --score_pool 7                          # SnapKV + pooling (W=32)
  lb --model "$m" --method nacl --nacl_seed 0                                       # NACL (last 16 tokens, 12:7)
  lb --model "$m" --method nexus --nexus_variant token                              # Nexus Sampling (reported variant)
  lb --model "$m" --method streamingllm --n_sink 4
  lb --model "$m" --method keydiff
  lb --model "$m" --method l2norm
  lb --model "$m" --method triattention --triattention_stats "runs/triattention_stats/${m}_synth_stats.pt"
  lb --model "$m" --method kvzip --gpus_per_model 2
done
for w in 32768 1 16; do lb --model llama3-8b --method snap --window $w --ada_kv; done     # + Ada-KV (Table 2)
lb --model llama3-8b --method qtrust --kernel --tau 1 --ada_kv
score_all
python experiments/longbench/tables.py --only group,app_group,app_budgets
python experiments/longbench/budget_curve.py --models llama3-8b --out figures/budget_curve_llama.pdf
python experiments/longbench/budget_curve.py --models qwen2,mistral-7b-v03 --out figures/budget_curve_app.pdf
