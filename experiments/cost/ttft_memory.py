"""Time to first token and peak memory for one request (Appendix C, Table C.2): SnapKV, Q-Trust and LAQ++ on one GPU.

Prompts are real LongBench documents (narrativeqa, gov_report, qasper) cut to each length, with a question at the end.
Each method is warmed up, then measured `--reps` times; the table reports the fastest time to first token and the
peak memory minus the model weights.

    CUDA_VISIBLE_DEVICES=0 python experiments/cost/ttft_memory.py --lengths 16384 32768 65536 --stop_on_oom \
        --out outputs/cost/ttft_memory.jsonl
    python experiments/cost/ttft_memory.py --table outputs/cost/ttft_memory.jsonl
"""
import argparse
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.common import chdir_root

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="llama3-8b"); ap.add_argument("--budget", type=int, default=128)
ap.add_argument("--lengths", type=int, nargs="+", default=[16384, 32768, 65536])
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--gen", type=int, default=32)
ap.add_argument("--methods", default="snapkv,qtrust,laq"); ap.add_argument("--data", default="datasets/longbench")
ap.add_argument("--out", default="outputs/cost/ttft_memory.jsonl")
ap.add_argument("--stop_on_oom", action="store_true", help="lengths ascending: stop a method at its first OOM")
ap.add_argument("--table", default=None, help="print Table C.2 from this jsonl and exit")
a = ap.parse_args()
chdir_root()

NAMES = {"snapkv": "SnapKV", "qtrust": "Q-Trust", "laq": "LAQ++"}
if a.table:
    recs = [json.loads(l) for l in open(a.table) if l.strip()]
    lens = sorted({r["n_tok"] for r in recs})
    print("TTFT (s)            " + "  ".join(f"{n:>9d}" for n in lens))
    for m in NAMES:
        cells = []
        for n in lens:
            r = [x for x in recs if x["method"] == m and x["n_tok"] == n]
            cells.append("OOM" if r and r[-1].get("oom") else (f"{r[-1]['ttft_s']:.2f}" if r else "-"))
        print(f"  {NAMES[m]:18s}" + "  ".join(f"{c:>9s}" for c in cells))
    print("Peak memory excluding model weights (GiB)")
    for m in NAMES:
        cells = []
        for n in lens:
            r = [x for x in recs if x["method"] == m and x["n_tok"] == n]
            cells.append("OOM" if r and r[-1].get("oom") else (f"{r[-1]['peak_gib'] - r[-1]['weights_gib']:.1f}" if r else "-"))
        print(f"  {NAMES[m]:18s}" + "  ".join(f"{c:>9s}" for c in cells))
    sys.exit(0)

import torch                                                              # noqa: E402
import utils as U                                                         # noqa: E402
from kvcompress.compress import CompressionConfig                         # noqa: E402

torch.set_grad_enabled(False)
model, tok = U.load_model(a.model)
BASE = dict(recent_budget=16, n_sink=0, observation_window=16, total_budget=a.budget)
CFG = {"snapkv": dict(BASE, compression_method="snap"),
       "qtrust": dict(BASE, compression_method="qtrust", tau=1.0, kernel=True),
       "laq": dict(BASE, compression_method="laq")}

docs = []
for ds in ("narrativeqa", "gov_report", "qasper"):
    with open(f"{a.data}/{ds}.jsonl", encoding="utf-8") as f:
        docs += [json.loads(l)["input_prompt"] for l in f if l.strip()]
ids_all = tok("\n\n".join(sorted(docs, key=len, reverse=True)[:20]), add_special_tokens=False).input_ids
QUESTION = "\n\nNow, answer the question: what is the main topic of the documents above? Answer in one sentence."


def prompt_ids(n):
    body = tok.decode(ids_all[: n - 64])
    return tok(U.build_chat_prompt(body + QUESTION, a.model, tok, "narrativeqa"), return_tensors="pt").input_ids.to(model.device)


def one(cfg, x, gen):
    model.init_cache(None if cfg is None else CompressionConfig(cfg))
    for layer in model.model.layers:              # drop the cache the pre-hook left from the previous run
        layer.self_attn._kv_cache = None
    gc.collect(); torch.cuda.empty_cache()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=gen, min_new_tokens=gen,
                   do_sample=False, num_beams=1, pad_token_id=tok.eos_token_id, num_logits_to_keep=1)
    torch.cuda.synchronize()
    return time.perf_counter() - t, torch.cuda.max_memory_allocated() / 2 ** 30


weights = torch.cuda.memory_allocated() / 2 ** 30
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
dead = set()
with open(a.out, "a") as out:
    for n in a.lengths:
        x = prompt_ids(n)
        for m in a.methods.split(","):
            if m in dead:
                continue
            try:
                one(CFG[m], x, 2)                                         # warm-up
                ttft, t_gen, mem = [], [], []
                for _ in range(a.reps):
                    t1, m1 = one(CFG[m], x, 1); ttft.append(t1); mem.append(m1)
                    t2, _ = one(CFG[m], x, a.gen); t_gen.append(t2)
                rec = dict(model=a.model, budget=a.budget, n_tok=int(x.shape[1]), method=m, ttft_s=min(ttft),
                           gen_s=min(t_gen), gen_tokens=a.gen, peak_gib=max(mem), weights_gib=weights)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:     # the Triton kernels raise RuntimeError on OOM
                if not isinstance(e, torch.cuda.OutOfMemoryError) and "out of memory" not in str(e).lower():
                    raise
                rec = dict(model=a.model, budget=a.budget, n_tok=int(x.shape[1]), method=m, oom=True)
                if a.stop_on_oom:
                    dead.add(m)
            torch.cuda.empty_cache()
            print(json.dumps(rec), flush=True); out.write(json.dumps(rec) + "\n"); out.flush()
print("done:", a.out)
