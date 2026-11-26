# Many-shot GSM8K with chain-of-thought (Appendix F, Table F.2)

The many-shot GSM8K setting of ChunkKV, used as a long-context reasoning test, with the same reasoning model,
DeepSeek-R1-Distill-Llama-8B (shortname `r1-llama-8b` in `config/model2path.json`). The KV cache is compressed once
after prefill to a retained share of the prompt (2% and 5%), and the model then reasons with that cache.

| File | What it does |
|---|---|
| `gsm8k_eval.py` | Builds the prompts, generates (one model instance per GPU, resumable) and scores every answer. |
| `gsm8k_table.py` | Prints Table F.2: accuracy per method and retained share, and Q-Trust minus SnapKV. |

## Setting

- **Prompt.** An instruction ("Solve the last question. Please reason step by step, and put your final answer within
  \boxed{}."), then 50 chain-of-thought exemplars from the GSM8K train split in the format of Wei et al.
  (`Q: ...` / `A: <reasoning> The answer is X.`, calculator annotations `<<...>>` removed), then `Q: <test question>`,
  wrapped in the model's chat template. The exemplars are the first 50 of a seed-0 shuffle of the train split
  (`numpy.random.RandomState(0).permutation`) and are the same for every question. The instruction comes first so
  that the question stays at the end of the prompt, inside the observation window. Prompts are about 7.2K tokens.
- **Compression.** Prefill only: after the prompt is processed, each layer and KV head keeps
  `max(32, round(ratio x prompt tokens))` entries (16 recent tokens always kept, no sink tokens, observation window 16).
  SnapKV = `compression_method="snap"`, Q-Trust = `compression_method="qtrust", tau=1.0, kernel=True`; full cache =
  no compression.
- **Decoding.** Greedy, up to 2,048 new tokens, stops at the end-of-sequence token, on all 1,319 test questions.
- **Scoring.** The answer is the number in the last `\boxed{}` (else the number after "The answer is", else the last
  number in the output); it is correct if it equals the reference number after `####`.
- **Tokenizer.** The model's tokenizer config names `LlamaTokenizerFast`, which transformers 5.10 loads as a
  sentencepiece-style `LlamaTokenizer` that drops spaces and newlines, while its `tokenizer.json` is byte-level BPE.
  `gsm8k_eval.py` checks a round trip and falls back to the generic fast tokenizer (the ids of Llama-3.1) when it fails.

## Data

By default the data is the Hugging Face dataset [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k)
(config `main`), downloaded on first use. To use local files instead, pass `--data_dir` with a directory holding the
`main` config's `train-*.parquet` and `test-*.parquet` (the files of that dataset repo).

## Commands

```bash
python experiments/gsm8k/gsm8k_eval.py --dry_run          # CPU only: builds the prompts, prints their mean length
python experiments/gsm8k/gsm8k_eval.py --model r1-llama-8b --methods full,snapkv,qtrust --ratios 0.02,0.05 \
    --gpus 0,1,2,3,4,5,6,7
python experiments/gsm8k/gsm8k_table.py
```

This is 1,319 x 5 = 6,595 generations of up to 2,048 tokens. `--max_samples N` runs only the first N questions (smoke
test). Reruns skip the questions already in the output files.

## Output files

```
outputs/gsm8k/                                     ($GSM8K_OUTPUT or --output_dir)
  r1-llama-8b/
    full/test.jsonl
    snapkv_r0.02/test.jsonl   snapkv_r0.05/test.jsonl
    qtrust_r0.02/test.jsonl   qtrust_r0.05/test.jsonl
```

One line per question: `idx`, `gold`, `answer` (extracted), `correct`, `pred` (full output), `input_len` (prompt
tokens), `budget` (KV entries kept per layer and KV head; `null` for the full cache), `gen_len`, `hit_cap` (stopped at
2,048 tokens).
