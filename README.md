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
2. **Query weights (Eq. 6).** The request queries get weight 1 and every other query its first-hop score:
   `w(q) ∝ 1` if `q` is in the last `W`, else `s(q)`, normalized to `Σ_q w(q) = 1`.
3. **Selective computation.** Other queries with `w(q) < τ / N` (τ times the uniform weight) are dropped and never
   computed; the request rows are always computed. `τ = 0` is the dense version.
4. **Second hop (Eq. 7).** `score(i) = Σ_{q ≥ i} w(q) A(q, i)  ∝  s(i) + Σ_{q ∉ last W} s(q) A(q, i)`. The first
   term is the request's direct attention; the second collects the keys that the queries of those tokens refer to,
   so a value stated far from where the request's topic is mentioned is still found.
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
| `qtrust/` | Q-Trust and every baseline of the paper as one transformers-v5 attention plugin (H2O, TOVA, SnapKV (+ max pooling), StreamingLLM, KeyDiff, L2-norm, TriAttention, KVzip, NACL, Nexus Sampling, Lookahead Q-Cache, and Ada-KV head-wise budgets). Model-agnostic (Llama, Qwen2, Mistral, ...). |
| `qtrust/compress.py` | The mechanism: on prefill, score every key, select the kept indices, and shrink the cache, per layer and KV head. |
| `qtrust/scorers/twohop.py` | The Q-Trust score (steps 2 to 4 above); `scorers/` and `selectors/` hold the other methods. |
| `qtrust/kernels.py` | Triton kernels for the two Q-Trust score passes. They reuse the row log-sum-exp (LSE) that FlashAttention-2 already computes, so `A(q, i) = exp(q·k_i·scale − LSE_q)` needs no softmax recomputation. |
| `longbench.py`, `longbench_eval.py` | LongBench generation (multi-GPU, resumable) and scoring. |
| `experiments/` | Every other experiment: Section 2 observations, NIAH, cost and serving, prompt layouts, HELMET, GSM8K, tables, figures, bootstrap CIs. |
| `scripts/` | One script per group of paper results (see [Reproducing the paper](#reproducing-the-paper)). |
| `tests/test_kernel_vs_reference.py` | Checks the Triton path against a plain fp32 PyTorch computation (random GQA inputs, dense and sparse). |
| `examples/run_qtrust.py` | Generates with the full cache and with Q-Trust on a synthetic needle-in-a-haystack prompt. |
| `config/`, `datasets/`, `utils.py` | Model and dataset settings, the LongBench builder, model loading and chat formats. |

## Quick start

```python
from transformers import AutoTokenizer
from qtrust import CompressionConfig, load_pipeline_model

name = "meta-llama/Llama-3.1-8B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = load_pipeline_model(name)                       # bf16, attention routed through the "qtrust" plugin

model.init_cache(CompressionConfig(compression_method="qtrust", observation_window=16, total_budget=128,
                                   recent_budget=16, tau=1.0, kernel=True))
# Q-Trust + pooling: add score_fwd_pool=4. SnapKV: compression_method="snap". No compression: model.init_cache(None)
ids = tok(long_prompt, return_tensors="pt").input_ids.to(model.device)
out = model.generate(ids, max_new_tokens=64, do_sample=False)   # a fresh compressed cache per call
```

```bash
python tests/test_kernel_vs_reference.py
python examples/run_qtrust.py --model meta-llama/Llama-3.1-8B-Instruct --budget 128
```

`kernel=False` computes the same scores in plain PyTorch (no Triton needed; slower and uses more memory).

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
| Table 2, Figure 3, Table B.1, Figure B.1, Table C.1 | `scripts/longbench_main.sh` | `tables.py --only group,app_group,app_budgets`, `figures/budget_curve_*.pdf` |
| Tables 4, 5, 6 and D.1 | `scripts/longbench_ablation.sh` | `tables.py --only window,tau,temp,app_window` |
| Table 3, rows and time versus τ, Table E.1, Table F.1 | `scripts/cost.sh` | printed by each script |
| Figure 4 (NIAH) | `scripts/niah.sh` | `figures/fig_niah.pdf` |
| Appendix A (NACL settings, Nexus Sampling variants), Appendix E (LAQ++) | `scripts/longbench_baselines.sh` | `tables.py --only app_baselines` |
| Table D.2 (prompt layouts) | `scripts/longbench_layouts.sh` | `tables.py --only app_layout` |
| Table G.1 (HELMET) | `scripts/helmet.sh` | `experiments/helmet/helmet_table.py` |
| Table G.2 (many-shot GSM8K) | `scripts/gsm8k.sh` | `experiments/gsm8k/gsm8k_table.py` |
| Table H.1 (other definitions of informativeness) | `scripts/observation.sh` | `analyze_intervene.py` on `runs/intervene_*_{raw,value,outpert}` |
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
- Timings (Table 3, Tables E.1 and F.1) were measured on one RTX 3090 and scale with the GPU.

## License

MIT (see `LICENSE`). The LongBench metrics in `longbench_eval.py` follow the LongBench code (MIT), and the HELMET
experiments use the HELMET repository (MIT) for inputs, post-processing and judge prompts.
