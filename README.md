# Q-Trust

Code for **"Not All Queries Are Equal: Identifying Informative Queries for KV Cache Compression"** (ICLR 2027):
the method, and every experiment, table, and figure of the paper.

Q-Trust decides which KV entries to keep right after prefill. Like SnapKV or H2O, it scores every key by the
attention it receives from prefill queries and keeps the top `budget`. The difference is **which queries it
trusts**: the attention of the request (the last `W` prompt tokens) tells it which prompt positions matter, and the
queries at those positions are trusted to point to the keys that generation will need.

## Algorithm

For one layer and one KV head (prefill of `N` tokens, `A(q, i)` = causal attention probability, summed over the
query heads that share the KV head under GQA):

1. **First hop.** Attention of the request to every key: `s(j) = Σ_{t ∈ last W} A(t, j)` (the SnapKV score).
2. **Query weights.** Every query is weighted by its first-hop score, `w(q) ∝ s(q)`, normalized to `Σ_q w(q) = 1`.
3. **Selective computation.** Queries with `w(q) < τ / N` (τ times the uniform weight) are dropped and never
   computed. `τ = 0` is the dense version.
4. **Second hop.** `score(i) = Σ_{q ≥ i} w(q) A(q, i)`: each key collects the attention of the queries the request
   points to, so a value stated far from where the request's topic is mentioned is still found.
5. **Selection.** The last `recent` tokens are always kept; the remaining `budget − recent` slots go to the
   highest-scoring keys among positions `[0, N − recent)`, independently per layer and KV head.

**Q-Trust + pooling** (optional) inserts one step between 4 and 5: each key takes the highest score among itself and
the `r` keys before it, `score'(i) = max_{i−r ≤ j ≤ i} score(j)` (`r = 4` in the paper). Attention is causal, so the
second hop adds score only to keys before a trusted query; the pooling also keeps the tokens just after a selected
span.

Defaults for every experiment: `W = 16`, `recent = 16`, `τ = 1`, no attention-sink tokens forced, and a budget of
128 KV entries per layer and KV head unless stated otherwise.

## Installation

```bash
conda create -n qtrust python=3.12 -y && conda activate qtrust
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # install torch first
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.8 (CUDA 12.8), transformers 5.10.2 and Triton 3.4 (bundled with PyTorch) on
RTX 3090 and RTX 4090 GPUs (24 GB). Models load from the Hugging Face Hub by the ids in `config/model2path.json`
(`llama3-8b`, `qwen2`, `mistral-7b-v03`, and `r1-llama-8b` for GSM8K); Llama needs an accepted license
(`huggingface-cli login`).

## Repository layout

| Path | What it is |
|---|---|
| `qtrust/` | **The method**, standalone (no dependency on the rest of the repository). |
| `kvcompress/` | The engine of every experiment: one transformers-v5 attention plugin that runs Q-Trust and all baselines (H2O, TOVA, SnapKV (+ max pooling), StreamingLLM, KeyDiff, L2-norm, TriAttention, KVzip, NACL, Nexus Sampling, Lookahead Q-Cache) and Ada-KV head-wise budgets. Its Q-Trust kernel path imports `qtrust/kernels.py`. |
| `longbench.py`, `longbench_eval.py` | LongBench generation (multi-GPU, resumable) and scoring. |
| `experiments/` | Every other experiment: Section 2 observations, NIAH, cost and serving, prompt layouts, HELMET, GSM8K, tables, figures, bootstrap CIs. |
| `scripts/` | One script per group of paper results (see [Reproducing the paper](#reproducing-the-paper)). |
| `config/`, `datasets/`, `utils.py` | Model and dataset settings, the LongBench builder, model loading and chat formats. |

### The method package `qtrust/`

| File | What it is |
|---|---|
| `qtrust/reference.py` | **The algorithm in plain PyTorch**, steps 1 to 5 and the pooling, one function each. Read this first; it is the specification. |
| `qtrust/hf.py` | Drop-in use with Hugging Face transformers v5: an attention function registered as `"qtrust"` and a cache (`QTrustCache`) that is compressed after prefill. Model-agnostic (Llama, Qwen2, Mistral, ...). |
| `qtrust/fast.py` | The same scores with Triton kernels (equal to the reference up to about 1e-6). |
| `qtrust/kernels.py` | Triton kernels for the two score passes. They reuse the row log-sum-exp (LSE) that FlashAttention-2 already computes, so `A(q, i) = exp(q·k_i·scale − LSE_q)` needs no softmax recomputation. |
| `tests/test_kernel_vs_reference.py` | Checks the Triton path against the reference (random GQA inputs, dense and sparse). |
| `examples/run_qtrust.py` | Generates with the full cache and with Q-Trust on a synthetic needle-in-a-haystack prompt. |

## Quick start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from qtrust.hf import enable_qtrust, QTrustCache

name = "meta-llama/Llama-3.1-8B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
enable_qtrust(model)                                    # switch attention to "qtrust"

ids = tok(long_prompt, return_tensors="pt").input_ids.to(model.device)
cache = QTrustCache(model.config, budget=128, window=16, recent=16, tau=1.0)   # a fresh cache per prompt
# Q-Trust + pooling: QTrustCache(model.config, budget=128, window=16, recent=16, tau=1.0, pool=4)
out = model.generate(ids, past_key_values=cache, max_new_tokens=64, do_sample=False)
```

```bash
python tests/test_kernel_vs_reference.py
python examples/run_qtrust.py --model meta-llama/Llama-3.1-8B-Instruct --budget 128
```

`use_kernel=False` runs the pure-PyTorch reference (no Triton needed; slower and uses more memory).

## Porting Q-Trust to another framework (vLLM, SGLang, TensorRT-LLM, llama.cpp, ...)

What the method needs from the host, per layer, right after the prefill attention:

1. **Post-RoPE queries `q [H, N, D]` and keys `k [KV, N, D]`** of the whole prompt, at the positions the attention
   used.
2. **Attention probabilities `A(q, i)`**, either recomputed (`reference.py`, a softmax over each row) or recovered
   from the FlashAttention row LSE (`kernels.py`, no softmax). With the LSE, the kernel path costs two extra passes
   over Q·K and no memory beyond `[KV, N]`.
3. **GQA:** sum the attention of the `G = H / KV` query heads that share a KV head. Scores and the selection are per
   KV head, because the cache is stored per KV head.
4. **Eviction:** keep `budget` entries per layer and KV head (`select_keys`) and gather keys *and* values with the
   same indices. Different KV heads keep different positions.
5. **Positions after eviction:** the next token's RoPE position stays `N` (the true token count), not the shortened
   cache length. `QTrustCache.get_seq_length` does this in transformers; a paged engine keeps the logical position
   counter separate from the number of stored slots.
6. **Decoding** is unchanged: it attends to the kept entries and the newly generated tokens (nothing is evicted
   during decoding).

Cost: the first hop reads the last `W` query rows (`O(W·N)`), the second hop the kept query rows (`O(|Q|·N)`, about
13% of the rows at `τ = 1` on 8K-token prompts). With the kernels, prefill time grows by 2.1%, 2.4%, 3.5% and 4.6%
at 4K, 8K, 16K and 32K tokens (Llama-3.1-8B, RTX 3090).

`qtrust/` assumes batch size 1 and an unpadded prompt (one causal prefill), as in all experiments except the
serving benchmark; there, `kvcompress/` scores the requests of a batch one after another with the same kernels.

## Reproducing the paper

Run everything from the repository root. Every script takes `GPUS=0,1,...` (default: all visible GPUs) and
`MODELS="..."` (default: the three models of the paper); LongBench runs resume where they stopped. Predictions go to
`result_txt/pred/<budget>/<run>/`, analysis runs to `runs/`, measurements to `outputs/`, and figures to `figures/`.

```bash
bash scripts/prepare_data.sh          # LongBench, request spans, prompt layouts, TriAttention calibration
```

| Paper result | Script | Prints / draws |
|---|---|---|
| Figure 1, Table 1, Section 2.4 | `scripts/observation.sh` | `experiments/observation/analyze_*.py`, `figures/fig_infoquery.pdf` |
| Table 2, Figure 3, Table A.1, Figure A.1, Table B.1 | `scripts/longbench_main.sh` | `tables.py --only group,app_group,app_budgets`, `figures/budget_curve_*.pdf` |
| Tables 4, 5, 6 and C.3 | `scripts/longbench_ablation.sh` | `tables.py --only window,tau,temp,app_window` |
| Table 3, rows and time versus τ, Table C.2, Table E.1 | `scripts/cost.sh` | printed by each script |
| Figure 4 (NIAH) | `scripts/niah.sh` | `figures/fig_niah.pdf` |
| Table C.1 (NACL, Nexus Sampling, LAQ++, original SnapKV) | `scripts/longbench_baselines.sh` | `tables.py --only app_related` |
| Table D.1 (prompt layouts) | `scripts/longbench_layouts.sh` | `tables.py --only app_layout` |
| Table F.1 (HELMET) | `scripts/helmet.sh` | `experiments/helmet/helmet_table.py` |
| Table F.2 (many-shot GSM8K) | `scripts/gsm8k.sh` | `experiments/gsm8k/gsm8k_table.py` |
| Table G.1 (other definitions of informativeness) | `scripts/observation.sh` | `analyze_intervene.py` on `runs/intervene_*_{raw,value,outpert}` |
| Significance of the stated differences | `scripts/significance.sh` | paired bootstrap 95% CIs |

`python experiments/longbench/tables.py` prints every LongBench table at once from whatever runs exist (missing
runs print as `-`). Figure 2 (the illustrative example of Q-Trust) is a drawing, not an experiment.

### LongBench runs by hand

```bash
M=llama3-8b; B=128
python longbench.py --model $M --budget $B --method qtrust --kernel --tau 1                      # Q-Trust
python longbench.py --model $M --budget $B --method qtrust --kernel --tau 1 --score_fwd_pool 4   # Q-Trust + pooling
python longbench.py --model $M --budget $B --method snap --window 16                             # SnapKV
python longbench.py --model $M --budget $B --method snap --window 16 --score_pool 7              # SnapKV + pooling
python longbench.py --model $M --budget $B --method snap --window 1                              # TOVA
python longbench.py --model $M --budget $B --method snap --window 32768                          # H2O
python longbench.py --model $M --budget $B --method qtrust --kernel --tau 1 --ada_kv             # + Ada-KV (any method)
python longbench_eval.py result_txt/pred/$B/${M}_qtrust_16_${B}_kern_tau1                        # -> result.json
```

Each model instance takes `--gpus_per_model` GPUs (2 on 24 GB cards for budgets 512 and 1024, KVzip and LAQ++); all
visible GPUs are used. Prompts longer than 32K tokens are truncated in the middle. `--kernel` and the PyTorch path
compute the same scores up to floating-point error. `--recent_budget 0` is treated as the default 16.

### HELMET and GSM8K

`experiments/helmet/README.md` and `experiments/gsm8k/README.md` describe the setup of these two benchmarks (the
HELMET repository and data, the citation NLI model, and the LLM judge). The judge is selected with `--judge`;
**the default is Claude through the Anthropic API** (`ANTHROPIC_API_KEY`), and `--judge gemini` uses the Gemini API
(`GEMINI_API_KEY`).

### Reproducibility notes

- All runs use greedy decoding in bf16. Results are deterministic for a given GPU type and software stack, but not
  bit-identical across GPU types, so a rerun on other hardware can move LongBench averages by a few tenths of a
  point, and the 315-prompt analyses of Section 2 somewhat more.
- The Section 2 analyses and the NIAH prompts use long documents chosen as described in the paper; the scripts
  build them from the data you point them to.
- Timings (Table 3, Tables C.2 and E.1) were measured on one RTX 3090 and scale with the GPU.

## License

MIT (see `LICENSE`). The LongBench metrics in `longbench_eval.py` follow the LongBench code (MIT), and the HELMET
experiments use the HELMET repository (MIT) for inputs, post-processing and judge prompts.
