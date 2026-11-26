"""Table F.1: HELMET average over the seven categories per model and method, at 8K and 16K, KV budget 1024.

Each dataset uses HELMET's official metric, a category is the mean of its datasets, and the HELMET average is the
mean of the seven categories. Summ is Multi-LexSum only (InfiniteBench Sum is excluded). Cite uses the eval_alce
aggregates written by cite_nli.py; Multi-LexSum and NarrativeQA use the judge outputs written by judge.py.

    python experiments/helmet/helmet_table.py                         # judge outputs <result>.claude.json
    python experiments/helmet/helmet_table.py --judge gemini --categories
    python experiments/helmet/helmet_table.py --judge gemini --judge_override mistral-7b-v03@8192=claude

--judge is the judge-output tag (claude, claude-cli, gemini, or one of them + _single); --judge_override sets it for one
model (and optionally one length), comma-separated.
"""
import argparse
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = {"llama3-8b": "Llama-3.1-8B", "qwen2": "Qwen2.5-7B", "mistral-7b-v03": "Mistral-7B-v0.3"}
METHODS = {"snapkv": "SnapKV", "qtrust": "Q-Trust", "full": "Full cache"}
# category -> [(dataset prefix, metric)]; "judge-*" metrics come from judge.py, alce_* from cite_nli.py
CATEGORIES = {
    "Recall": [("json_kv", "substring_exact_match"), ("ruler_niah_mk_2", "ruler_recall"),
               ("ruler_niah_mk_3", "ruler_recall"), ("ruler_niah_mv", "ruler_recall")],
    "RAG": [("kilt_nq", "substring_exact_match"), ("kilt_triviaqa", "substring_exact_match"),
            ("kilt_hotpotqa", "substring_exact_match"), ("kilt_popqa", "substring_exact_match")],
    "Re-rank": [("msmarco", "NDCG@10")],
    "Cite": [("alce_asqa", "str_em"), ("alce_asqa", "citation_rec"), ("alce_asqa", "citation_prec"),
             ("alce_qampari", "qampari_rec_top5"), ("alce_qampari", "citation_rec"), ("alce_qampari", "citation_prec")],
    "LongQA": [("narrativeqa", "judge-score"), ("infbench_qa", "rougeL_f1"), ("infbench_choice", "exact_match")],
    "Summ": [("multi_lexsum", "judge-f1")],
    "ICL": [("icl_trec_coarse", "exact_match"), ("icl_trec_fine", "exact_match"), ("icl_banking77", "exact_match"),
            ("icl_clinic150", "exact_match"), ("icl_nlu", "exact_match")],
}


def find(run_dir, prefix, length, suffix):
    fs = [f for f in glob.glob(os.path.join(run_dir, f"{prefix}*{suffix}")) if f"_in{length}_" in os.path.basename(f)]
    return sorted(fs)[0] if fs else None


def dataset_score(run_dir, prefix, metric, length, judge):
    """Score on a 0-100 scale, or None if the result (or its judge output) is missing."""
    if metric.startswith("judge"):
        f = find(run_dir, prefix, length, f".{judge}.json")
        if f is None:
            return None
        avg = json.load(open(f))["averaged_metrics"]
        v = avg.get(metric)
        if v is None:
            return None
        return v / 3 * 100 if metric == "judge-score" else v * 100     # NarrativeQA: fluency x correctness, 0-3
    f = find(run_dir, prefix, length, ".json.score")
    return None if f is None else json.load(open(f)).get(metric)


def category_scores(out_root, model, method, budget, length, judge):
    """{category: score or None}, plus the list of missing datasets."""
    run_dir = os.path.join(out_root, model, f"{method}_{budget}")
    cats, missing = {}, []
    for c, items in CATEGORIES.items():
        v = [dataset_score(run_dir, p, m, length, judge) for p, m in items]
        missing += [p for (p, _), x in zip(items, v) if x is None]
        cats[c] = None if any(x is None for x in v) else float(np.mean(v))
    return cats, sorted(set(missing))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output_dir", default=os.environ.get("HELMET_OUTPUT", os.path.join(ROOT, "outputs", "helmet")))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--lengths", default="8192,16384")
    ap.add_argument("--budget", default="1024")
    ap.add_argument("--judge", default="claude", help="judge-output tag used for Multi-LexSum and NarrativeQA")
    ap.add_argument("--judge_override", default="", help="model[@length]=tag,... e.g. mistral-7b-v03@8192=claude")
    ap.add_argument("--categories", action="store_true", help="also print the seven category scores")
    a = ap.parse_args()
    out_root = os.path.abspath(a.output_dir)
    models, methods = a.models.split(","), a.methods.split(",")
    lengths = [int(x) for x in a.lengths.split(",")]
    override = dict(kv.split("=") for kv in a.judge_override.split(",") if kv)
    judge_for = lambda model, L: override.get(f"{model}@{L}", override.get(model, a.judge))

    res, notes = {}, []
    for L in lengths:
        for model in models:
            for m in methods:
                cats, missing = category_scores(out_root, model, m, a.budget, L, judge_for(model, L))
                res[L, model, m] = cats
                if missing:
                    notes.append(f"{model} {m} {L // 1024}K: missing {', '.join(missing)}")

    print(f"HELMET average over the seven categories, KV budget {a.budget} "
          f"(judge: {a.judge}{', overrides ' + a.judge_override if override else ''})\n")
    head = f"{'Length':8s}{'Method':18s}" + "".join(f"{MODELS.get(x, x):>18s}" for x in models)
    print(head + "\n" + "-" * len(head))
    for L in lengths:
        for i, m in enumerate(methods):
            row = f"{(str(L // 1024) + 'K') if i == 0 else '':8s}{METHODS.get(m, m):18s}"
            for model in models:
                c = res[L, model, m]
                row += f"{np.mean(list(c.values())):18.2f}" if all(v is not None for v in c.values()) else f"{'n/a':>18s}"
            print(row)
        if "snapkv" in methods and "qtrust" in methods:
            row = f"{'':8s}{'Q-Trust - SnapKV':18s}"
            for model in models:
                q, s = res[L, model, "qtrust"], res[L, model, "snapkv"]
                ok = all(v is not None for v in list(q.values()) + list(s.values()))
                row += f"{np.mean(list(q.values())) - np.mean(list(s.values())):+18.2f}" if ok else f"{'n/a':>18s}"
            print(row)
        print()

    if a.categories:
        for L in lengths:
            for model in models:
                print(f"{MODELS.get(model, model)}, {L // 1024}K")
                print(f"  {'category':10s}" + "".join(f"{METHODS.get(m, m):>12s}" for m in methods))
                for c in CATEGORIES:
                    vals = [res[L, model, m][c] for m in methods]
                    print(f"  {c:10s}" + "".join(f"{v:12.1f}" if v is not None else f"{'n/a':>12s}" for v in vals))
            print()
    if notes:
        print("Incomplete:\n  " + "\n  ".join(notes))


if __name__ == "__main__":
    main()
