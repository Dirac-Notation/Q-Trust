#!/bin/bash
# Paired bootstrap 95% CIs (4,000 resamples within each task) for the comparisons stated as significant in the paper.
source "$(dirname "$0")/common.sh"
P=result_txt/pred/128
ci() { echo "== $1 - $2"; python experiments/longbench/paired_bootstrap.py "$P/$1" "$P/$2"; }
for m in $MODELS; do
  Q=${m}_qtrust_16_128_kern_tau1
  for b in snap_16_128 snap_16_128_pool7 snap_32_128 snap_32_128_pool7 nacl_16_128_r0.368_seed0 nexus_16_128_token; do
    ci $Q ${m}_$b
  done
  ci ${m}_qtrust_16_128_fwdpool4_kern_tau1 ${m}_snap_16_128_pool7
done
ci llama3-8b_qtrust_16_128_ada_kern_tau1 llama3-8b_snap_16_128_ada                 # Ada-KV (Section 4.5)
