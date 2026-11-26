#!/bin/bash
# Table 3 (prefill time added by Q-Trust), Table 5 (rows computed and added time versus tau), Table C.2 (TTFT and
# peak memory against LAQ++) and Table E.1 (concurrent serving). Llama-3.1-8B; timings are for one RTX 3090 (24 GB)
# and change with the GPU. DOCS: five documents of at least 32K tokens (a JSON list of [name, token_ids] or a jsonl
# with a "context" field); the same documents are cut to every length.
source "$(dirname "$0")/common.sh"
: "${DOCS:?set DOCS to the long documents used for the timing runs}"
G=(${GPUS//,/ })
mkdir -p outputs/cost outputs/serving
CUDA_VISIBLE_DEVICES=${G[0]} python experiments/cost/prefill_cost.py --mode table --docs "$DOCS" --lens 4096,8192,16384 \
    --out outputs/cost/prefill_1gpu.json
CUDA_VISIBLE_DEVICES=${G[0]},${G[1]} python experiments/cost/prefill_cost.py --mode table --docs "$DOCS" --lens 32768 \
    --out outputs/cost/prefill_32k.json                                             # 32K on two GPUs
CUDA_VISIBLE_DEVICES=${G[0]} python experiments/cost/prefill_cost.py --mode tau --docs "$DOCS" --lens 16384 \
    --out outputs/cost/prefill_tau.json
CUDA_VISIBLE_DEVICES=${G[0]} python experiments/cost/rows_computed.py --data datasets/longbench --out outputs/cost/rows.json
CUDA_VISIBLE_DEVICES=${G[0]} python experiments/cost/ttft_memory.py --lengths 16384 32768 65536 --stop_on_oom \
    --out outputs/cost/ttft_memory.jsonl
python experiments/cost/ttft_memory.py --table outputs/cost/ttft_memory.jsonl
CUDA_VISIBLE_DEVICES=${G[0]} python experiments/serving/serve_batch.py --lengths 8192 16384 \
    --out outputs/serving/serve_batch.jsonl
python experiments/serving/serve_table.py outputs/serving/serve_batch.jsonl
CUDA_VISIBLE_DEVICES=${G[0]} python tests/test_kernel_vs_reference.py                 # kernel accuracy (Section 3.3)
