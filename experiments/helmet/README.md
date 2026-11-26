# HELMET (Appendix F, Table F.1)

HELMET at 8K and 16K input tokens, KV budget 1024 per layer and KV head, for SnapKV, Q-Trust and the full cache on
Llama-3.1-8B-Instruct (`llama3-8b`), Qwen2.5-7B-Instruct (`qwen2`) and Mistral-7B-Instruct-v0.3 (`mistral-7b-v03`).
Table F.1 reports the HELMET average over the seven categories (Recall, RAG, Re-rank, Cite, LongQA, Summ, ICL); the
Summ category is Multi-LexSum only.

| File | What it does |
|---|---|
| `helmet_eval.py` | Builds every input with HELMET's own code (data loading, prompt templates, truncation, chat template, shots, generation length, stop tokens, seed 42), generates with this repository's pipeline (one worker per GPU group, resumable), and post-processes and scores with HELMET's own `post_process`, writing HELMET's result-JSON format. |
| `cite_nli.py` | Cite scores with HELMET's `eval_alce.py` (citation recall and precision by the TRUE NLI model). |
| `judge.py` | LLM-judge scores for the two datasets HELMET scores with a model, Multi-LexSum and NarrativeQA, with HELMET's judge prompts unchanged. Backend `claude` (default) or `gemini`. |
| `helmet_table.py` | Prints Table F.1 (add `--categories` for the per-category scores). |
| `helmet_compat.py` | Imports HELMET's data module and tokenization under transformers v5 (see its docstring). |

Method settings (as in every other experiment): 16 recent tokens always kept, no sink tokens, observation window 16;
SnapKV = `compression_method="snap"`, Q-Trust = `compression_method="qtrust", tau=1.0, kernel=True`.

## Setup

Run everything from the repository root, in the environment of the top-level README (`pip install -r requirements.txt`).

1. **HELMET code and data.** The inputs are built with HELMET at commit
   [`aeadacc`](https://github.com/princeton-nlp/HELMET/commit/aeadacc6593e9a222a84b0660b186a4e23d2efda)
   (`aeadacc6593e9a222a84b0660b186a4e23d2efda`, 2026-09-19, "Merge pull request #44", unmodified). Its data archive
   is about 7 GB once extracted.
   ```bash
   git clone https://github.com/princeton-nlp/HELMET data/HELMET
   git -C data/HELMET checkout aeadacc6593e9a222a84b0660b186a4e23d2efda
   (cd data/HELMET && bash scripts/download_data.sh)     # data.tar.gz from huggingface.co/datasets/princeton-nlp/HELMET
   ```
   Another location works with `export HELMET_DIR=/path/to/HELMET` (or `--helmet_dir`).

2. **NLU loading script (ICL).** HELMET's ICL NLU task loads `xingkunliuxtracta/nlu_evaluation_data`, which has been
   deleted from the Hugging Face Hub. `helmet_compat.py` routes it to the canonical loading script of Hugging Face
   datasets 2.4.0, which reads the same CSV:
   ```bash
   wget -O data/nlu_evaluation_data.py \
       https://raw.githubusercontent.com/huggingface/datasets/2.4.0/datasets/nlu_evaluation_data/nlu_evaluation_data.py
   ```
   (or `export HELMET_NLU_SCRIPT=/path/to/nlu_evaluation_data.py`). Loading scripts need `datasets<4.0.0`, as pinned
   in `requirements.txt`.

3. **HELMET's metric packages** and the NLTK sentence tokenizer used by `eval_alce.py`:
   ```bash
   pip install pytrec_eval rouge_score nltk
   python -c "import nltk; nltk.download('punkt_tab')"
   ```

4. **Hugging Face access.** The models are downloaded by their ids in `config/model2path.json` (Llama-3.1 is gated:
   accept its license and log in with `huggingface-cli login`). On first use HELMET also downloads `deepmind/narrativeqa`,
   `allenai/multi_lexsum`, `xinrongzhang2022/infinitebench`, `CogComp/trec`, `PolyAI/banking77` and `clinc/clinc_oos`
   from the Hub; set `HF_DATASETS_CACHE` to a disk with room for them.

5. **Cite NLI model.** `cite_nli.py` loads `google/t5_xxl_true_nli_mixture` (T5-XXL, downloaded on first use) in
   bf16, about 22 GB; give each process two 24 GB GPUs.

6. **Judge API key.** The judge backend is chosen with `--judge`:

   | `--judge` | API and SDK | Key | Default `--model` |
   |---|---|---|---|
   | `claude` (default) | Anthropic Messages API, `anthropic` | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` |
   | `claude-cli` | Claude Code CLI (`claude -p`), billed to your Claude subscription's usage limit | `claude` logged in | `claude-sonnet-5-5` |
   | `gemini` | Gemini API, `google-genai` | `GEMINI_API_KEY` | `gemini-3.8-flash` |

   Both packages are in `requirements.txt`; only the one you use is needed (`claude-cli` needs neither). HELMET's own judge is GPT-4o at temperature
   0.1; here each judge runs with its API's default sampling settings (Gemini 3.8 Flash at its default thinking level).

## Commands, in order

```bash
export HELMET_DIR=data/HELMET            # default; shown for clarity

# 1. Generation and rule-based scoring (GPU). Each run resumes where it stopped.
for m in llama3-8b qwen2 mistral-7b-v03; do
  python experiments/helmet/helmet_eval.py --model $m --methods snapkv,qtrust,full \
      --lengths 8192,16384 --budget 1024 --gpus 0,1,2,3,4,5,6,7
done

# 2. Cite (GPU, two GPUs per process).
CUDA_VISIBLE_DEVICES=0,1 python experiments/helmet/cite_nli.py --shard 0 --nshards 4 &
CUDA_VISIBLE_DEVICES=2,3 python experiments/helmet/cite_nli.py --shard 1 --nshards 4 &
CUDA_VISIBLE_DEVICES=4,5 python experiments/helmet/cite_nli.py --shard 2 --nshards 4 &
CUDA_VISIBLE_DEVICES=6,7 python experiments/helmet/cite_nli.py --shard 3 --nshards 4 &
wait

# 3. LLM judge for Multi-LexSum and NarrativeQA (API). Check the key and the model first.
export ANTHROPIC_API_KEY=...             # or GEMINI_API_KEY with --judge gemini
python experiments/helmet/judge.py --smoke
python experiments/helmet/judge.py --dry_run            # lists the result files still to judge
python experiments/helmet/judge.py

# 4. Table F.1
python experiments/helmet/helmet_table.py               # add --judge gemini if step 3 used Gemini
```

Smoke test of step 1 without a long run: `--max_samples 5` (outputs go to `<method>_<budget>_n5/`), or `--dry_run`
to only build the inputs on the CPU (it prints the number of samples and the mean input length per dataset).

By default `helmet_eval.py` skips InfiniteBench Sum (`--skip_datasets infbench_sum`), which is not part of Table F.1;
`--skip_datasets ''` runs every dataset of the HELMET configs, and `judge.py --datasets infbench_sum` judges it.

Judge calls: with the default batching, one Multi-LexSum result file (100 samples) takes 50 calls (fluency 10 per call,
recall and precision 5 per call) and one NarrativeQA file 10 calls, so Table F.1 (3 models x 3 methods x 2 lengths)
takes about 1,080 calls, plus re-asks of items whose batched reply could not be parsed. `--single` uses HELMET's
original one prompt per item instead (about 7,200 calls). `--workers` sets the number of concurrent calls. Replies are
cached in `outputs/helmet/judge_cache.jsonl`; if a run stops (rate limits that do not clear, network loss), rerunning
the same command resumes from the cache.

To score some groups with a different judge, judge them with that backend and give the table an override, e.g.
```bash
python experiments/helmet/judge.py --judge claude --models mistral-7b-v03 --lengths 8192
python experiments/helmet/helmet_table.py --judge gemini --judge_override mistral-7b-v03@8192=claude
```

## Output files

```
outputs/helmet/                                    ($HELMET_OUTPUT or --output_dir)
  judge_cache.jsonl                                every judge reply (judge.py)
  <model>/
    errors.jsonl                                   samples that failed (out of memory); a rerun retries them
    <method>_1024/                                 method = snapkv | qtrust | full
      <dataset>_v1_<test file>_in<length>_size<n>_shots<k>_sampFalsemax<gen>min0t0.0p1.0_chat<bool>_42.json
                                                   HELMET result JSON (per-sample outputs and metrics)
      <same name>.gen.jsonl                        raw generations, one line per sample (resume)
      <same name>.json.score                       averaged metrics (helmet_eval.py; for alce_* by cite_nli.py)
      multi_lexsum_*.claude.json, narrativeqa_*.claude.json
                                                   judge outputs (judge.py; .gemini.json with --judge gemini,
                                                   .claude_single.json / .gemini_single.json with --single)
```

Metrics read by `helmet_table.py` (HELMET's official metric per dataset; a category is the mean of its datasets, the
HELMET average is the mean of the seven categories):

| Category | Datasets (metric) |
|---|---|
| Recall | JSON KV (substring exact match), RULER MK-2, MK-3, MV (recall) |
| RAG | NQ, TriviaQA, HotpotQA, PopQA (substring exact match) |
| Re-rank | MS MARCO (NDCG@10) |
| Cite | ASQA (str_em, citation recall, citation precision), QAMPARI (rec top-5, citation recall, citation precision) |
| LongQA | NarrativeQA (judge: fluency x correctness / 3), InfiniteBench QA (ROUGE-L F1), InfiniteBench MC (exact match) |
| Summ | Multi-LexSum (judge: fluency x F1 of key-point recall and precision) |
| ICL | TREC coarse, TREC fine, Banking77, Clinc150, NLU (exact match) |

## Differences from HELMET's own pipeline

- Generation runs through this repository's compressed-cache pipeline (greedy, HELMET's generation lengths and stop
  tokens) instead of HELMET's `HFModel`; inputs and post-processing are HELMET's own code.
- The judge is Claude or Gemini instead of GPT-4o, and by default several items are graded per call (above).
- Two dataset names HELMET uses no longer resolve on the Hub and are routed to equivalent sources
  (`helmet_compat.py`).
