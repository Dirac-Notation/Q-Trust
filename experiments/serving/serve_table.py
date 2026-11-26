"""Table E.1 from the output of serve_batch.py.

    python experiments/serving/serve_table.py outputs/serving/serve_batch.jsonl
Rows: latency of one 16K request, largest batch at 16K and 8K, peak memory at batch 1 (16K, with the model weights),
decode and end-to-end throughput at the largest batch (16K). With several reps, the lowest latency is used.
"""
import json
import sys
from collections import defaultdict

recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
METHODS = [m for m in ("full", "snapkv", "qtrust") if any(r["method"] == m for r in recs)]
NAMES = {"full": "Full cache", "snapkv": "SnapKV", "qtrust": "Q-Trust"}


def near(r, L):
    return abs(r["length"] - L) <= 128            # requested length vs the tokenized length


best = defaultdict(dict)                          # (method, L) -> batch -> best record
for r in recs:
    if r.get("oom"):
        continue
    for L in (8192, 16384):
        if near(r, L):
            cur = best[(r["method"], L)].get(r["batch"])
            if cur is None or r["latency_s"] < cur["latency_s"]:
                best[(r["method"], L)][r["batch"]] = r


def cell(m, L, f):
    d = best.get((m, L), {})
    return f(d) if d else "-"


rows = [
    ("Latency of one request, 16K (s)", lambda m: cell(m, 16384, lambda d: f"{d[1]['latency_s']:.2f}" if 1 in d else "-")),
    ("Largest batch, 16K", lambda m: cell(m, 16384, lambda d: str(max(d)))),
    ("Largest batch, 8K", lambda m: cell(m, 8192, lambda d: str(max(d)))),
    ("Peak memory at batch 1, 16K, with weights (GiB)", lambda m: cell(m, 16384, lambda d: f"{d[1]['peak_gib']:.2f}" if 1 in d else "-")),
    ("Decode throughput at the largest batch, 16K (tokens/s)", lambda m: cell(m, 16384, lambda d: f"{d[max(d)]['decode_tok_s']:.0f}")),
    ("End-to-end throughput at the largest batch, 16K (tokens/s)", lambda m: cell(m, 16384, lambda d: f"{d[max(d)]['throughput_tok_s']:.1f}")),
]
w = max(len(r[0]) for r in rows)
print(f"{'':{w}s}  " + "  ".join(f"{NAMES[m]:>10s}" for m in METHODS))
for name, f in rows:
    print(f"{name:{w}s}  " + "  ".join(f"{f(m):>10s}" for m in METHODS))
