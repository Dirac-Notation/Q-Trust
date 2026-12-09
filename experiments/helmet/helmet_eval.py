"""HELMET at 8K and 16K with prefill-time KV compression (Appendix G, Table G.1).

Inputs are built exactly as HELMET's eval.py builds them: data.load_data + model_utils.tokenize with the evaluated
model's tokenizer and HELMET's per-task config (chat template, shots, generation length, newline stop, seed 42).
Generation runs through this repository's pipeline (utils.load_model + init_cache + greedy generate, one persistent
worker per GPU group). Outputs are post-processed and scored with HELMET's own post_process and written in HELMET's
result-JSON format, so cite_nli.py (Cite) and judge.py (Multi-LexSum, NarrativeQA) run on them.

    export HELMET_DIR=data/HELMET        # see README.md (HELMET commit aeadacc)
    python experiments/helmet/helmet_eval.py --model llama3-8b --methods snapkv,qtrust,full --gpus 0,1,2,3

--max_samples N caps the samples per (dataset, length) for smoke tests; --dry_run only builds the inputs (no GPU).
Outputs: <output_dir>/<model>/<method>_<budget>/<HELMET result name>.json (+ .score). Per-sample generations go to a
sibling .gen.jsonl, so an interrupted run resumes where it stopped.
"""
import argparse
import copy
import gc
import json
import multiprocessing as mp
import os
import random
import sys
import threading
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = dict(recent_budget=16, n_sink=0)                       # same as the LongBench runs
METHODS = {"snapkv": dict(compression_method="snap", observation_window=16),
           "qtrust": dict(compression_method="qtrust", observation_window=16, tau=1.0, kernel=True),
           "full": None}
CONFIGS = ["recall", "rag", "rerank", "cite", "longqa", "summ", "icl"]


def stop_ids(tok, gen_cfg_eos, stop_nl, model_name):
    """As HELMET's HFModel: the generation-config eos ids, plus the newline tokens when stop_new_line is set."""
    ids = list(gen_cfg_eos) if isinstance(gen_cfg_eos, (list, tuple)) else [gen_cfg_eos]
    if stop_nl:
        ids = list(set([tok.convert_tokens_to_ids(t) for t in ["\n", "Ċ", "ĊĊ", "<0x0A>"]] + ids))
        if "llama" in model_name.lower() and tok.unk_token_id in ids:
            ids.remove(tok.unk_token_id)
    return [int(x) for x in ids if x is not None]


def out_name(ds, test_file, L, n, shots, gen, chat):
    """HELMET eval.py's result file name (tag v1, seed 42, greedy)."""
    test_name = os.path.splitext(os.path.basename(test_file))[0] if test_file else ""
    return f"{ds}_v1_{test_name}_in{L}_size{n}_shots{shots}_sampFalsemax{gen}min0t0.0p1.0_chat{chat}_42.json"


def worker(gpu, a, jobs, out_q):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)                 # this repository's utils.py, ahead of HELMET's utils.py
    import torch
    import utils as U
    torch.set_grad_enabled(False)
    model, tok = U.load_model(a.model)
    while True:
        job = jobs.get()
        if job is None:
            break
        key, idx, m, ids, gen, stops = job
        cfg = None if METHODS[m] is None else U.CompressionConfig(total_budget=a.budget, **COMMON, **METHODS[m])
        x = torch.as_tensor(ids, dtype=torch.long, device=model.device).unsqueeze(0)
        err, g = None, None
        for attempt in range(2):             # an out-of-memory error (e.g. a shared card) gets one retry
            try:
                model.init_cache(cfg)
                with torch.inference_mode():
                    g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=gen,
                                       min_new_tokens=0, do_sample=False, eos_token_id=stops,
                                       pad_token_id=tok.pad_token_id or tok.eos_token_id)
                err = None
                break
            except torch.OutOfMemoryError as e:
                err = f"OOM on GPU {gpu}: {str(e)[:200]}"
                g = e = None                 # drop the traceback (its frames hold the failed step's tensors)
                gc.collect(); torch.cuda.empty_cache(); time.sleep(30)
        if err is not None:                  # left out; a rerun picks the sample up again
            out_q.put((key, idx, m, dict(error=err)))
        else:
            text = tok.decode(g[0, x.shape[1]:], skip_special_tokens=True)
            out_q.put((key, idx, m, dict(output=text, input_len=int(x.shape[1]), output_len=int(g.shape[1] - x.shape[1]))))
        del g
        torch.cuda.empty_cache()
    out_q.put(None)


def score_and_write(path, d, meta, gens):
    """HELMET eval.py's post-processing and aggregation for one (method, dataset, length)."""
    metrics, results = defaultdict(list), []
    for idx, test_item in enumerate(d["data"]):
        if idx not in gens:
            continue
        output = dict(gens[idx])
        if not meta["use_chat_template"]:
            output["output"] = d["system_template"].format(**test_item) + output["output"]
        mets, others = d["post_process"](output, test_item)
        output.update({**others, **mets})
        for k, v in mets.items():
            metrics[k].append(v)
        metrics["input_len"].append(output["input_len"]); metrics["output_len"].append(output["output_len"])
        r = {**test_item, **output}; r.pop("context", None); r.pop("input_ids", None)
        results.append(r)
    avg = {k: float(np.mean(v)) * (100 if "_len" not in k else 1) for k, v in metrics.items()}
    json.dump(dict(args=meta, data=results, metrics=metrics, averaged_metrics=avg), open(path, "w"), indent=1, default=str)
    if "alce" not in os.path.basename(path):     # Cite is scored by cite_nli.py, which writes its own .score
        json.dump(avg, open(path + ".score", "w"), indent=1)
    return avg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="llama3-8b", help="shortname in config/model2path.json")
    ap.add_argument("--methods", default="snapkv,qtrust,full", help=f"comma-separated, from {sorted(METHODS)}")
    ap.add_argument("--configs", default=",".join(CONFIGS), help="HELMET categories (configs/<name>_short.yaml)")
    ap.add_argument("--lengths", default="8192,16384")
    ap.add_argument("--budget", type=int, default=1024, help="KV entries kept per layer and KV head")
    ap.add_argument("--skip_datasets", default="infbench_sum",
                    help="HELMET datasets not run (prefix match). InfiniteBench Sum is not part of Table G.1; "
                         "pass '' to run every dataset of the configs")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids")
    ap.add_argument("--gpus_per_model", type=int, default=1, help="GPUs per worker (>1 splits the model with device_map auto)")
    ap.add_argument("--max_samples", type=int, default=None, help="cap samples per (dataset, length), for smoke tests")
    ap.add_argument("--dry_run", action="store_true", help="only build the inputs, no generation")
    ap.add_argument("--helmet_dir", default=None, help="HELMET checkout (default: $HELMET_DIR or data/HELMET)")
    ap.add_argument("--output_dir", default=os.environ.get("HELMET_OUTPUT", os.path.join(ROOT, "outputs", "helmet")))
    a = ap.parse_args()
    for m in a.methods.split(","):
        if m not in METHODS:
            ap.error(f"unknown method {m!r}")
    out_root = os.path.abspath(a.output_dir)
    sys.path.insert(0, HERE)
    import helmet_compat as HC
    helmet_dir = os.path.abspath(a.helmet_dir or HC.HELMET_DIR)
    from transformers import AutoTokenizer, GenerationConfig
    path = json.load(open(os.path.join(ROOT, "config", "model2path.json")))[a.model]
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos = GenerationConfig.from_pretrained(path).eos_token_id
    HD, _, tokenize = HC.load_helmet(helmet_dir)     # also moves into the HELMET checkout (relative data paths)
    methods = a.methods.split(",")
    lengths = {int(x) for x in a.lengths.split(",")}
    skip = [s for s in a.skip_datasets.split(",") if s]
    tag = "" if a.max_samples is None else f"_n{a.max_samples}"

    ctx = mp.get_context("spawn")
    jobs, out_q = ctx.Queue(maxsize=256), ctx.Queue()
    gl = [g for g in a.gpus.split(",") if g != ""]
    groups = [",".join(gl[i:i + a.gpus_per_model]) for i in range(0, len(gl) - a.gpus_per_model + 1, a.gpus_per_model)]
    procs = [] if a.dry_run else [ctx.Process(target=worker, args=(g, a, jobs, out_q)) for g in groups]
    for p in procs:
        p.start()

    state, lock = {}, threading.Lock()        # key -> dict(data, meta, paths, expected, gens[m], fh[m])

    def collector():
        live = len(procs)
        while live:
            item = out_q.get()
            if item is None:
                live -= 1; continue
            key, idx, m, gen = item
            if "error" in gen:
                print(f"[helmet] ERROR {a.model} {m} {key} sample {idx}: {gen['error']}", flush=True)
                with open(os.path.join(out_root, a.model, "errors.jsonl"), "a") as f:
                    f.write(json.dumps(dict(key=key, idx=idx, method=m, budget=a.budget, **gen)) + "\n")
                continue
            with lock:
                st = state[key]
                st["fh"][m].write(json.dumps(dict(idx=idx, **gen)) + "\n"); st["fh"][m].flush()
                st["gens"][m][idx] = gen
                if len(st["gens"][m]) == st["expected"]:
                    avg = score_and_write(st["paths"][m], st["data"], st["meta"], st["gens"][m])
                    st["fh"][m].close()
                    print(f"[helmet] {a.model} {m} {key}: "
                          + ", ".join(f"{k}={v:.2f}" for k, v in avg.items() if "_len" not in k), flush=True)

    th = threading.Thread(target=collector, daemon=True)
    th.start()

    total = 0
    for cname in a.configs.split(","):
        cfg, rows = HC.read_config(helmet_dir, cname)
        for ds, L, gen, test_file, demo_file in rows:
            if L not in lengths or any(ds.startswith(s) for s in skip):
                continue
            n_req = a.max_samples or cfg["max_test"]
            hargs = argparse.Namespace(shots=cfg["shots"], seed=42, max_test_samples=n_req)
            random.seed(42)                   # eval.py seeds right before load_data
            t0 = time.time()
            d = HD.load_data(hargs, ds, test_file, demo_file)
            key = f"{ds}@{L}"
            meta = dict(model=a.model, budget=a.budget, dataset=ds, input_max_length=L, generation_max_length=gen,
                        use_chat_template=cfg["chat"], stop_new_line=cfg["stop_nl"], shots=cfg["shots"],
                        max_test_samples=n_req)
            stops = stop_ids(tok, eos, cfg["stop_nl"], path)
            inputs = []
            for s0 in d["data"]:
                s = copy.deepcopy(dict(s0))
                enc = tokenize(s, d, tok, max_length=L, generation_max_length=gen, use_chat_template=cfg["chat"],
                               system_message=None)
                inputs.append(np.asarray(enc.input_ids[0], dtype=np.int32))
            n = len(inputs)
            print(f"[prep] {key}: {n} samples, mean {np.mean([len(x) for x in inputs]):.0f} tokens, "
                  f"{time.time() - t0:.0f}s", flush=True)
            if a.dry_run:
                continue
            paths, gens, fh = {}, {}, {}
            for m in methods:
                odir = os.path.join(out_root, a.model, f"{m}_{a.budget}{tag}")
                os.makedirs(odir, exist_ok=True)
                paths[m] = os.path.join(odir, out_name(ds, test_file, L, n_req, cfg["shots"], gen, cfg["chat"]))
                gpath = paths[m][:-len(".json")] + ".gen.jsonl"
                gens[m] = ({r["idx"]: {k: v for k, v in r.items() if k != "idx"} for r in map(json.loads, open(gpath))}
                           if os.path.exists(gpath) else {})
                fh[m] = open(gpath, "a")
            with lock:
                state[key] = dict(data=d, meta=meta, paths=paths, expected=n, gens=gens, fh=fh)
            for m in methods:
                if len(gens[m]) == n:
                    if not os.path.exists(paths[m]):
                        score_and_write(paths[m], d, meta, gens[m])
                    continue
                for i, x in enumerate(inputs):
                    if i not in gens[m]:
                        jobs.put((key, i, m, x, gen, stops)); total += 1
    print(f"[helmet] all inputs prepared, {total} generations queued", flush=True)
    for _ in procs:
        jobs.put(None)
    for p in procs:
        p.join()
    th.join(timeout=60)
    print("[helmet] done", flush=True)


if __name__ == "__main__":
    main()
