#!/bin/bash
# Figure 4: Needle-in-a-Haystack, Llama-3.1-8B, budget 128 (220 prompts: 4 lengths x 11 depths x 5 needles).
# HAYSTACK_DIR: a directory of jsonl files with a "context" field (the paper used long source documents of
# narrativeqa, gov_report, qmsum, multi_news, qasper and multifieldqa_en, not LongBench samples).
source "$(dirname "$0")/common.sh"
: "${HAYSTACK_DIR:?set HAYSTACK_DIR to a directory of jsonl files with a \"context\" field}"
python experiments/niah/build_niah.py --haystack_dir "$HAYSTACK_DIR" --out datasets/niah_single.jsonl
shards experiments/niah/niah_eval.py --data datasets/niah_single.jsonl --out runs/niah_llama3-8b --budget 128
python experiments/niah/fig_niah.py --data datasets/niah_single.jsonl --runs runs/niah_llama3-8b --out figures/fig_niah.pdf
