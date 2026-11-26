#!/bin/bash
# Table C.1: the original SnapKV setting, NACL, Nexus Sampling and LAQ++ at budget 128 (all three models), plus the
# NACL settings searched on Llama-3.1-8B and LAQ++ at budgets 256 and 512 (Appendix C text).
source "$(dirname "$0")/common.sh"
for m in $MODELS; do
  lb --model "$m" --method snap --window 32 --recent_budget 32 --score_pool 7      # SnapKV, original setting
  lb --model "$m" --method nacl --nacl_seed 0                                     # NACL: last 16 tokens, 12:7
  lb --model "$m" --method nexus --nexus_variant token                            # Nexus Sampling (reported variant)
  lb --model "$m" --method laq --gpus_per_model 2                                 # LAQ++ (holds the full cache)
done
m=llama3-8b
for r in 0.3684 0.7778; do for p in 0 0.01; do                                    # NACL search: 12:7 / 2:7, last 16 / 1%
  lb --model $m --method nacl --nacl_random_frac $r --nacl_proxy_pct $p --nacl_seed 0
done; done
for s in 1 2; do lb --model $m --method nacl --nacl_seed $s; done                 # NACL seeds
lb --model $m --method nexus --nexus_variant paper                                # Nexus Sampling as in the paper
for B in 256 512; do lb --model $m --budget $B --method laq --gpus_per_model 2; done
score_all
python experiments/longbench/tables.py --only app_related
