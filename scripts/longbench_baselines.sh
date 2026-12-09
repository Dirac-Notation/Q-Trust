#!/bin/bash
# Appendix A (settings of NACL and Nexus Sampling) and Appendix E (Lookahead Q-Cache): the NACL settings searched on
# Llama-3.1-8B, NACL seeds, the block-level Nexus Sampling of its paper, and LAQ++ at budget 128.
# The reported NACL and Nexus Sampling runs of Table 2 and Table B.1 are in scripts/longbench_main.sh.
source "$(dirname "$0")/common.sh"
m=llama3-8b
for r in 0.3684 0.7778; do for p in 0 0.01; do                                    # NACL search: 12:7 / 2:7, last 16 / 1%
  lb --model $m --method nacl --nacl_random_frac $r --nacl_proxy_pct $p --nacl_seed 0
done; done
for s in 1 2; do lb --model $m --method nacl --nacl_seed $s; done                 # NACL seeds
lb --model $m --method nexus --nexus_variant paper                                # Nexus Sampling as in its paper
for m in $MODELS; do
  lb --model "$m" --method laq --gpus_per_model 2                                 # LAQ++ (holds the full cache)
done
score_all
python experiments/longbench/tables.py --only app_baselines
