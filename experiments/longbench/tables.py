"""Print the paper's LongBench tables from the scored runs (result_txt/pred/<budget>/<run>/result.json).

Run names are the defaults of longbench.py, so every run in scripts/longbench_*.sh is found without arguments.
Missing runs print as "-".

    python experiments/longbench/tables.py                 # every table
    python experiments/longbench/tables.py --only group,window
Tables: group (Table 2), window (Table 4), tau (Table 5), temp (Table 6), app_group (Table B.1),
app_budgets (Table C.1), app_window (Table D.1), app_layout (Table D.2), app_baselines (Appendices A and E: NACL
settings, Nexus Sampling as in its paper, LAQ++).
"""
import argparse
import json
import os

GROUPS = [("SQA", "Single-doc QA"), ("MQA", "Multi-doc QA"), ("Sum.", "Summarization"), ("FS", "Few Shot"),
          ("Syn.", "Passage Retrieval"), ("Code", "Code Complete")]
QA6 = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique"]
MODELS = {"llama3-8b": "Llama-3.1-8B", "qwen2": "Qwen2.5-7B", "mistral-7b-v03": "Mistral-7B-v0.3"}

QT = "{m}_qtrust_{w}_{b}{x}_kern_tau1"                      # Q-Trust (tau = 1, kernels); {x}: extra options
RUNS = {
    "Full cache": "{m}_full_16_128",
    "L2-norm": "{m}_l2norm_16_{b}",
    "TriAttention": "{m}_triattention_16_{b}",
    "KeyDiff": "{m}_keydiff_16_{b}",
    "H2O": "{m}_snap_32768_{b}",
    "StreamingLLM": "{m}_streamingllm_16_{b}_nsink4",
    "KVzip": "{m}_kvzip_16_{b}",
    "TOVA": "{m}_snap_1_{b}",
    "NACL": "{m}_nacl_16_{b}_r0.368_seed0",
    "Nexus Sampling": "{m}_nexus_16_{b}_token",
    "SnapKV": "{m}_snap_16_{b}",
    "SnapKV ($W=32$)": "{m}_snap_32_{b}",
    "SnapKV + pooling": "{m}_snap_16_{b}_pool7",
    "SnapKV + pooling ($W=32$)": "{m}_snap_32_{b}_pool7",
    "Q-Trust": QT.replace("{w}", "16").replace("{x}", ""),
    "Q-Trust + pooling": QT.replace("{w}", "16").replace("{x}", "_fwdpool4"),
}
ADA = {"H2O + Ada-KV": "{m}_snap_32768_{b}_ada", "TOVA + Ada-KV": "{m}_snap_1_{b}_ada",
       "SnapKV + Ada-KV": "{m}_snap_16_{b}_ada", "Q-Trust + Ada-KV": QT.replace("{w}", "16").replace("{x}", "_ada")}
MAIN = ["L2-norm", "TriAttention", "KeyDiff", "H2O", "StreamingLLM", "KVzip", "NACL", "Nexus Sampling", "TOVA",
        "SnapKV", "SnapKV ($W=32$)", "SnapKV + pooling", "SnapKV + pooling ($W=32$)", "Q-Trust", "Q-Trust + pooling"]

PRED = "result_txt/pred"


def result(run, b):
    budget = 128 if "_full_" in run else b
    f = os.path.join(PRED, str(budget), run, "result.json")
    return json.load(open(f)) if os.path.exists(f) else None


def fmt(x):
    return "-" if x is None else f"{x:.2f}"


def group_row(r):
    if r is None:
        return [None] * (len(GROUPS) + 1)
    return [r["group_averages"].get(g) for _, g in GROUPS] + [r["overall_average"]]


def print_rows(title, header, rows):
    print(f"\n== {title}")
    w = max([len(h) for h, _ in rows] + [10])
    print(f"{'':{w}s}  " + "  ".join(f"{h:>8s}" for h in header))
    for name, vals in rows:
        print(f"{name:{w}s}  " + "  ".join(f"{fmt(v):>8s}" for v in vals))


def table_group(models=("llama3-8b",), title="Table 2: LongBench by task group, budget 128"):
    for m in models:
        rows = [("Full cache", group_row(result(RUNS["Full cache"].format(m=m), 128)))]
        rows += [(k, group_row(result(RUNS[k].format(m=m, b=128), 128))) for k in MAIN]
        if m == "llama3-8b" and "Table 2" in title:
            rows += [(k, group_row(result(v.format(m=m, b=128), 128))) for k, v in ADA.items()]
        print_rows(f"{title} ({MODELS[m]})", [g for g, _ in GROUPS] + ["Avg."], rows)


def table_app_budgets():
    for m in MODELS:
        rows = []
        for b in (256, 512, 1024) + ((2048, 4096) if m == "llama3-8b" else ()):
            for k in ("H2O", "TOVA", "SnapKV", "SnapKV + pooling", "Q-Trust", "Q-Trust + pooling"):
                rows.append((f"{b} {k}", group_row(result(RUNS[k].format(m=m, b=b), b))))
        print_rows(f"Table C.1: LongBench by task group at larger budgets ({MODELS[m]})",
                   [g for g, _ in GROUPS] + ["Avg."], rows)


def avg(run, b=128):
    r = result(run, b)
    return None if r is None else r["overall_average"]


def table_window(m="llama3-8b"):
    ws = [4, 8, 16, 32, 64, 128, 256]
    vals = [avg(QT.format(m=m, w=w, b=128, x="")) for w in ws]
    vals += [avg(QT.format(m=m, w=16, b=128, x=f"_span{s}")) for s in ("last", "full")]
    print_rows("Table 4: Q-Trust vs observation window (Llama-3.1-8B, budget 128)",
               [str(w) for w in ws] + ["last", "full"], [("LongBench", vals)])


def table_tau(m="llama3-8b"):
    taus = [0, 0.1, 0.25, 0.5, 1, 2, 4]
    run = lambda t: f"{m}_qtrust_16_128_kern" + ("" if t == 0 else f"_tau{t:g}")
    print_rows("Table 5: LongBench vs tau (rows computed: experiments/cost/rows_computed.py, "
               "added time: experiments/cost/prefill_cost.py --mode tau)",
               [f"{t:g}" for t in taus], [("LongBench", [avg(run(t)) for t in taus])])


def table_temp(m="llama3-8b"):
    Ts = [1, 2, 4, 8]
    run = lambda T: f"{m}_qtrust_16_128" + ("" if T == 1 else f"_T{T:g}") + "_kern"
    res = {T: result(run(T), 128) for T in Ts}
    rows = [(f"T={T}", group_row(res[T])) for T in Ts]
    if all(res.values()):                                      # best T for each dataset, then the usual averages
        best = {d: max(res[T]["individual_scores"][d] for T in Ts) for d in res[1]["individual_scores"]}
        task = json.load(open("config/task2dataset.json"))
        g = {name: sum(best[d] for d in ds if d in best) / len([d for d in ds if d in best]) for name, ds in task.items()}
        rows.append(("Best per task", [g[name] for _, name in GROUPS] + [sum(best.values()) / len(best)]))
    print_rows("Table 6: temperature of the query weight (Llama-3.1-8B, budget 128, tau = 0)",
               [g for g, _ in GROUPS] + ["Avg."], rows)


def table_app_baselines():
    m = "llama3-8b"
    nacl = [(f"NACL {lab}", avg(f"{m}_nacl_16_128_r{r}" + (f"_proxy{p:g}" if p else "") + "_seed0"))
            for lab, r, p in (("12:7, last 16", "0.368", 0), ("2:7, last 16", "0.778", 0),
                              ("12:7, last 1%", "0.368", 0.01), ("2:7, last 1%", "0.778", 0.01))]
    nacl += [(f"NACL 12:7, last 16, seed {s}", avg(f"{m}_nacl_16_128_r0.368_seed{s}")) for s in (0, 1, 2)]
    nacl += [("Nexus Sampling (blocks, as in its paper)", avg(f"{m}_nexus_16_128_paper"))]
    print_rows("Appendix A: NACL settings and Nexus Sampling variants (Llama-3.1-8B, budget 128)", ["Avg."],
               [(k, [v]) for k, v in nacl])
    print_rows("Appendix E: LAQ++ and Q-Trust, budget 128", list(MODELS.values()),
               [(k, [avg(v.format(m=mm, b=128)) for mm in MODELS]) for k, v in
                (("Q-Trust", RUNS["Q-Trust"]), ("LAQ++", "{m}_laq_16_{b}"))])


def table_app_window():
    rows = []
    for m in MODELS:
        for k, f in (("SnapKV", "{m}_snap_{w}_128"), ("SnapKV + pooling", "{m}_snap_{w}_128_pool7"),
                     ("Q-Trust", QT.replace("{x}", "").replace("{b}", "128")),
                     ("Q-Trust + pooling", QT.replace("{x}", "_fwdpool4").replace("{b}", "128"))):
            rows.append((f"{MODELS[m]} {k}", [avg(f.format(m=m, w=w)) for w in (8, 16, 32)]))
    print_rows("Table D.1: observation window, budget 128", ["W=8", "W=16", "W=32"], rows)


def table_app_layout(m="llama3-8b"):
    def qa6(run):
        r = result(run, 128)
        if r is None or any(d not in r["individual_scores"] for d in QA6):
            return None
        return sum(r["individual_scores"][d] for d in QA6) / len(QA6)
    rows = []
    for name, sfx in (("Original", ""), ("Instruction after the question", "_instruction_last"),
                      ("Question before the document", "_question_first")):
        rows.append((name, [qa6(f"{m}_snap_16_128{sfx}"), qa6(f"{m}_qtrust_16_128{sfx}_kern_tau1"),
                            qa6(f"{m}_full_16_128{sfx}")]))
    print_rows("Table D.2: six LongBench QA tasks per prompt layout (Llama-3.1-8B, budget 128)",
               ["SnapKV", "Q-Trust", "Full"], rows)


TABLES = {"group": table_group, "window": table_window, "tau": table_tau, "temp": table_temp,
          "app_group": lambda: table_group(("qwen2", "mistral-7b-v03"), "Table B.1: LongBench by task group, budget 128"),
          "app_budgets": table_app_budgets, "app_window": table_app_window, "app_layout": table_app_layout,
          "app_baselines": table_app_baselines}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(TABLES), help="comma-separated subset of: " + ", ".join(TABLES))
    ap.add_argument("--pred", default=PRED, help="prediction root (default result_txt/pred)")
    a = ap.parse_args()
    PRED = os.path.abspath(a.pred)
    os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    for t in a.only.split(","):
        TABLES[t]()
