"""Concurrent serving cost (Appendix E, Table E.1): full cache, SnapKV and Q-Trust on one GPU.

The b requests of a batch have the same length and are prefilled together in one forward pass; each request's cache
is compressed during that pass, and the batch then decodes `--gen` tokens together. The batch grows until the first
out-of-memory error. Prompts are real LongBench documents (narrativeqa, gov_report, qasper) cut to the length, with a
question at the end. Run with expandable memory segments (as in the paper) so that fragmentation does not decide the
largest batch:

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
        python experiments/serving/serve_batch.py --lengths 8192 16384 --out outputs/serving/serve_batch.jsonl
    python experiments/serving/serve_table.py outputs/serving/serve_batch.jsonl

Each line of the output: method, length, batch, time to first token of the batch (ttft_s), decode time, decode and
end-to-end throughput (tokens/s), and peak memory including the model weights (peak_gib); OOM lines have "oom": true.
`--check` compares batched with one-request-at-a-time greedy outputs instead.
"""
import argparse
import gc
import json
import os
import sys
import time

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.common import chdir_root

chdir_root()
import utils as U                                                         # noqa: E402
from kvcompress.compress import CompressionConfig, make_cache            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="llama3-8b"); ap.add_argument("--budget", type=int, default=128)
ap.add_argument("--lengths", type=int, nargs="+", default=[8192, 16384]); ap.add_argument("--gen", type=int, default=256)
ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 10, 12, 16])
ap.add_argument("--reps", type=int, default=1); ap.add_argument("--methods", default="full,snapkv,qtrust")
ap.add_argument("--data", default="datasets/longbench"); ap.add_argument("--out", default="outputs/serving/serve_batch.jsonl")
ap.add_argument("--check", action="store_true", help="batched vs one request at a time: same greedy tokens?")
a = ap.parse_args()
torch.set_grad_enabled(False)
model, tok = U.load_model(a.model)
BASE = dict(recent_budget=16, n_sink=0, observation_window=16, total_budget=a.budget)
CFG = {"full": None,
       "snapkv": dict(BASE, compression_method="snap"),
       "qtrust": dict(BASE, compression_method="qtrust", tau=1.0, kernel=True)}

docs = []
for ds in ("narrativeqa", "gov_report", "qasper"):
    with open(f"{a.data}/{ds}.jsonl", encoding="utf-8") as f:
        docs += [json.loads(l)["input_prompt"] for l in f if l.strip()]
ids_all = tok("\n\n".join(sorted(docs, key=len, reverse=True)[:60]), add_special_tokens=False).input_ids
QUESTION = "\n\nNow, answer the question: what is the main topic of the documents above? Answer in one sentence."


def requests(n, b):
    """b different prompts of exactly the same length (documents cut at different offsets), as one [b, n] tensor."""
    step = max(1, (len(ids_all) - n) // max(1, b))
    xs = []
    for i in range(b):
        body = tok.decode(ids_all[i * step: i * step + n - 64])
        xs.append(tok(U.build_chat_prompt(body + QUESTION, a.model, tok, "narrativeqa"), return_tensors="pt").input_ids)
    m = min(x.shape[1] for x in xs)
    return torch.cat([torch.cat([x[:, :1], x[:, 1 + x.shape[1] - m:]], 1) for x in xs], 0).to(model.device)


def clean():
    for layer in model.model.layers:
        layer.self_attn._kv_cache = None
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()


def run(cfg, X, gen):
    model.init_cache(None if cfg is None else CompressionConfig(cfg))
    clean()
    c = make_cache(model, None if cfg is None else CompressionConfig(cfg))
    torch.cuda.synchronize(); t = time.perf_counter()
    tk = model(input_ids=X, past_key_values=c, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize(); ttft = time.perf_counter() - t
    out = [tk]; t = time.perf_counter()
    for _ in range(gen - 1):
        tk = model(input_ids=tk, past_key_values=c, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
        out.append(tk)
    torch.cuda.synchronize(); dec = time.perf_counter() - t
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    del c
    return ttft, dec, peak, torch.cat(out, 1)


if a.check:
    X = requests(a.lengths[0], 3)
    for m in a.methods.split(","):
        _, _, _, ob = run(CFG[m], X, 32)
        same = [float((run(CFG[m], X[i:i + 1], 32)[3][0] == ob[i]).float().mean()) for i in range(X.shape[0])]
        print(f"[check] {m} n={X.shape[1]}: share of identical greedy tokens per request {same}", flush=True)
    sys.exit(0)

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "a") as fout:
    for m in a.methods.split(","):
        run(CFG[m], requests(a.lengths[0], 1), 8)                           # warm-up (Triton kernels compile on first use)
        for n in a.lengths:
            for b in tqdm(a.batches, desc=f"{m} {n}"):
                X = requests(n, b)
                try:
                    for r in range(a.reps):
                        ttft, dec, peak, _ = run(CFG[m], X, a.gen)
                        rec = dict(method=m, length=X.shape[1], batch=b, rep=r, gen=a.gen, ttft_s=ttft, decode_s=dec,
                                   decode_tok_s=b * (a.gen - 1) / dec, latency_s=ttft + dec,
                                   throughput_tok_s=b * a.gen / (ttft + dec), peak_gib=peak)
                        fout.write(json.dumps(rec) + "\n"); fout.flush()
                except torch.cuda.OutOfMemoryError as e:
                    fout.write(json.dumps(dict(method=m, length=n, batch=b, oom=True, msg=str(e)[:300])) + "\n"); fout.flush()
                    clean()
                    break
print("done:", a.out)
