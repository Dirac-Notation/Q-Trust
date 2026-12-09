"""Table G.2: many-shot GSM8K accuracy (%) per method and retained share, and Q-Trust minus SnapKV.

    python experiments/gsm8k/gsm8k_table.py [--model r1-llama-8b] [--ratios 0.02,0.05]
"""
import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(path):
    if not os.path.exists(path):
        return None
    return {r["idx"]: r for r in map(json.loads, open(path))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="r1-llama-8b")
    ap.add_argument("--ratios", default="0.02,0.05")
    ap.add_argument("--output_dir", default=os.environ.get("GSM8K_OUTPUT", os.path.join(ROOT, "outputs", "gsm8k")))
    a = ap.parse_args()
    base = os.path.join(os.path.abspath(a.output_dir), a.model)
    print(f"Many-shot GSM8K accuracy (%), {a.model}\n")
    print(f"{'Retained share':16s}{'SnapKV':>10s}{'Q-Trust':>10s}{'Q-Trust - SnapKV':>20s}{'questions':>11s}")
    for r in a.ratios.split(","):
        runs = {m: load(os.path.join(base, f"{m}_r{float(r):g}", "test.jsonl")) for m in ("snapkv", "qtrust")}
        label = f"{100 * float(r):g}%"
        if any(v is None for v in runs.values()):
            print(f"{label:16s}(missing: {', '.join(m for m, v in runs.items() if v is None)})")
            continue
        common = sorted(set(runs["snapkv"]) & set(runs["qtrust"]))        # the same questions for both methods
        acc = {m: 100 * np.mean([float(v[i]["correct"]) for i in common]) for m, v in runs.items()}
        print(f"{label:16s}{acc['snapkv']:10.2f}{acc['qtrust']:10.2f}{acc['qtrust'] - acc['snapkv']:+20.2f}{len(common):11d}")
    full = load(os.path.join(base, "full", "test.jsonl"))
    if full:
        print(f"{'Full cache':16s}{100 * np.mean([x['correct'] for x in full.values()]):15.2f}{'':25s}{len(full):11d}")
    else:
        print(f"{'Full cache':16s}(missing)")


if __name__ == "__main__":
    main()
