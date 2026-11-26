"""Cite scoring with HELMET's own eval_alce.py: ALCE str_em (ASQA) / qampari_rec_top5 (QAMPARI) plus citation recall
and precision judged by the TRUE NLI model google/t5_xxl_true_nli_mixture, exactly what HELMET's eval.py runs after
an ALCE dataset. The NLI model (T5-XXL, about 22 GB in bf16) is loaded once per process and reused across files;
give each process two 24 GB GPUs.

    CUDA_VISIBLE_DEVICES=0,1 python experiments/helmet/cite_nli.py --shard 0 --nshards 2 &
    CUDA_VISIBLE_DEVICES=2,3 python experiments/helmet/cite_nli.py --shard 1 --nshards 2 &

Writes <result json>.score next to every alce_* result file of the given budget (skips files that already have one).
"""
import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
JUDGE_SUFFIXES = (".gen.jsonl", ".claude.json", ".gemini.json", ".claude_single.json", ".gemini_single.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--budget", default="1024")
    ap.add_argument("--helmet_dir", default=None, help="HELMET checkout (default: $HELMET_DIR or data/HELMET)")
    ap.add_argument("--output_dir", default=os.environ.get("HELMET_OUTPUT", os.path.join(ROOT, "outputs", "helmet")))
    ap.add_argument("--dry_run", action="store_true", help="list the files this shard would score")
    a = ap.parse_args()
    out_root = os.path.abspath(a.output_dir)
    sys.path.insert(0, HERE)
    import helmet_compat as HC
    helmet_dir = os.path.abspath(a.helmet_dir or HC.HELMET_DIR)
    files = sorted(f for f in glob.glob(os.path.join(out_root, "*", f"*_{a.budget}", "alce_*.json"))
                   if not f.endswith(JUDGE_SUFFIXES))
    mine = [f for i, f in enumerate(files) if i % a.nshards == a.shard and not os.path.exists(f + ".score")]
    print(f"[cite] shard {a.shard}/{a.nshards}: {len(mine)} of {len(files)} ALCE result files to score", flush=True)
    if a.dry_run:
        print("\n".join(mine))
        return
    if not mine:
        return
    os.chdir(helmet_dir)
    sys.path.insert(0, helmet_dir)            # HELMET's eval_alce.py imports HELMET's utils.py
    import eval_alce
    from tqdm import tqdm
    for f in tqdm(mine, desc=f"cite shard {a.shard}"):
        eval_alce.main(["--f", f, "--citations"])
        print(f"[cite] done {f}", flush=True)
    print("[cite] done", flush=True)


if __name__ == "__main__":
    main()
