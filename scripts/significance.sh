#!/bin/bash
# Paired bootstrap 95% CIs (4,000 resamples within each task) for the comparisons stated as significant in the paper.
source "$(dirname "$0")/common.sh"
P=result_txt/pred/128
ci() { echo "== $1 - $2"; python experiments/longbench/paired_bootstrap.py "$P/$1" "$P/$2"; }
for m in $MODELS; do
  ci ${m}_qtrust_16_128_kern_tau1 ${m}_snap_16_128
  ci ${m}_qtrust_16_128_kern_tau1 ${m}_snap_16_128_pool7
  ci ${m}_qtrust_16_128_fwdpool4_kern_tau1 ${m}_snap_16_128_pool7
  ci ${m}_qtrust_16_128_kern_tau1 ${m}_snap_32_128_recent32_pool7
  ci ${m}_qtrust_16_128_kern_tau1 ${m}_nacl_16_128_r0.368_seed0
  ci ${m}_qtrust_16_128_kern_tau1 ${m}_nexus_16_128_token
done
