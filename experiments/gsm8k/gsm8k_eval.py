"""Many-shot GSM8K with chain-of-thought under prefill-only KV compression (Appendix G, Table G.2).

The setting of ChunkKV's many-shot GSM8K test with a reasoning model (DeepSeek-R1-Distill-Llama-8B):
  - prompt: an instruction, then 50 chain-of-thought exemplars from the GSM8K train split in the format of Wei et al.
    ("Q: ...\\nA: <reasoning> The answer is X.", calculator annotations removed; exemplars fixed by a seed-0
    shuffle of the train split), then "Q: <test question>", wrapped in the model's chat template (about 7.2K tokens);
    the instruction asks for the final answer within \\boxed{}. It comes first so that the question stays at the
    end of the prompt, inside the observation window.
  - the KV cache is compressed once after prefill to a retained share of the prompt (budget = max(32,
    round(ratio x prompt tokens)) per layer and KV head); decoding is greedy, up to 2,048 new tokens, stops at EOS.
  - answer = the number in the last \\boxed{}, else after "The answer is", else the last number; it is correct if it
    equals the reference number.

    python experiments/gsm8k/gsm8k_eval.py --gpus 0,1,2,3 --methods full,snapkv,qtrust --ratios 0.02,0.05
    python experiments/gsm8k/gsm8k_table.py

Data: the Hugging Face dataset openai/gsm8k (config main), or --data_dir with its train/test parquet files.
Outputs: <output_dir>/<model>/<method>_r<ratio>/test.jsonl and <output_dir>/<model>/full/test.jsonl; reruns resume.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMMON = dict(recent_budget=16, n_sink=0)
METHODS = {"full": None,
           "snapkv": dict(compression_method="snap", observation_window=16),
           "qtrust": dict(compression_method="qtrust", observation_window=16, tau=1.0, kernel=True)}
INSTRUCTION = "Solve the last question. Please reason step by step, and put your final answer within \\boxed{}.\n\n"


def clean(sol):
    """GSM8K solution -> (chain of thought ending in 'The answer is X.', reference number)."""
    body, ans = sol.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip().replace("\n", " ")
    return f"{body} The answer is {ans.strip()}.", ans.strip().replace(",", "")


def number(s):
    b = re.findall(r"\\boxed\{([^{}]*)\}", s)                    # the last \boxed{...}
    if b:
        nb = re.findall(r"-?[\d,]*\.?\d+", b[-1])
        if nb:
            return nb[-1].replace(",", "").rstrip(".")
    if "</think>" in s:
        s = s.split("</think>")[-1]
    m = re.search(r"[Tt]he answer is\s*\$?\s*(-?[\d,]*\.?\d+)", s)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    ns = re.findall(r"-?[\d,]*\.?\d+", s)
    return ns[-1].replace(",", "").rstrip(".") if ns else None


def same(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def load_tokenizer(path):
    """transformers v5 loads a tokenizer whose config names LlamaTokenizerFast (e.g. DeepSeek-R1-Distill-Llama) as a
    sentencepiece-style tokenizer that drops spaces and newlines, while its tokenizer.json is byte-level BPE. Fall back
    to the generic fast tokenizer when the round trip fails (its ids then equal Llama-3.1's)."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    tok = AutoTokenizer.from_pretrained(path)
    s = " a b\nc"
    ok = lambda t: t.decode(t(s, add_special_tokens=False).input_ids).strip() == s.strip()
    if not ok(tok):
        tok = PreTrainedTokenizerFast.from_pretrained(path)
        assert ok(tok), "tokenizer round trip still fails"
    return tok


def load_gsm8k(data_dir):
    from datasets import load_dataset
    if data_dir:
        files = {sp: sorted(glob.glob(os.path.join(data_dir, f"{sp}-*.parquet"))) for sp in ("train", "test")}
        if not files["train"] or not files["test"]:
            raise SystemExit(f"no train-*.parquet / test-*.parquet under {data_dir}")
        ds = load_dataset("parquet", data_files=files)
    else:
        ds = load_dataset("openai/gsm8k", "main")
    return ds["train"], ds["test"]


def worker(gpu, a, model_path, jobs, out_q):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    import gc
    import torch
    import utils as U
    torch.set_grad_enabled(False)
    model, _ = U.load_model(a.model)
    tok = load_tokenizer(model_path)
    while True:
        job = jobs.get()
        if job is None:
            break
        idx, m, ratio, ids = job
        n = len(ids)
        budget = None if METHODS[m] is None else max(32, int(round(ratio * n)))
        cfg = None if budget is None else U.CompressionConfig(total_budget=budget, **COMMON, **METHODS[m])
        x = torch.as_tensor(ids, dtype=torch.long, device=model.device).unsqueeze(0)
        res = None
        for attempt in range(2):             # an out-of-memory error (e.g. a shared card) gets one retry
            try:
                model.init_cache(cfg)
                with torch.inference_mode():
                    g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=a.max_new_tokens,
                                       num_beams=1, do_sample=False, pad_token_id=tok.eos_token_id,
                                       num_logits_to_keep=1)
                gen = g[0, n:].tolist()
                res = dict(pred=tok.decode(gen, skip_special_tokens=True), input_len=n, budget=budget,
                           gen_len=len(gen), hit_cap=len(gen) >= a.max_new_tokens)
                del g
                break
            except torch.OutOfMemoryError as e:
                res = dict(error=f"OOM on GPU {gpu}: {str(e)[:200]}")
                e = None
                gc.collect(); torch.cuda.empty_cache(); time.sleep(30)
        out_q.put((idx, m, ratio, res))
        torch.cuda.empty_cache()
    out_q.put(None)


def run_dir(out_root, model, m, r):
    return os.path.join(out_root, model, "full" if m == "full" else f"{m}_r{r:g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="r1-llama-8b", help="shortname in config/model2path.json")
    ap.add_argument("--methods", default="full,snapkv,qtrust", help=f"comma-separated, from {sorted(METHODS)}")
    ap.add_argument("--ratios", default="0.02,0.05", help="retained shares of the prompt")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids, one model instance per GPU")
    ap.add_argument("--shots", type=int, default=50)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--max_samples", type=int, default=None, help="first N test questions only, for smoke tests")
    ap.add_argument("--data_dir", default=None, help="directory with GSM8K main train-*.parquet / test-*.parquet "
                                                     "(default: the Hugging Face dataset openai/gsm8k)")
    ap.add_argument("--output_dir", default=os.environ.get("GSM8K_OUTPUT", os.path.join(ROOT, "outputs", "gsm8k")))
    ap.add_argument("--dry_run", action="store_true", help="only build and measure the prompts")
    a = ap.parse_args()
    methods = a.methods.split(",")
    for m in methods:
        if m not in METHODS:
            ap.error(f"unknown method {m!r}")
    out_root = os.path.abspath(a.output_dir)
    data_dir = os.path.abspath(a.data_dir) if a.data_dir else None
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    import utils as U
    model_path = json.load(open(os.path.join("config", "model2path.json")))[a.model]
    tok = load_tokenizer(model_path)
    train, test = load_gsm8k(data_dir)
    order = np.random.RandomState(0).permutation(len(train))[:a.shots]     # = pandas sample(frac=1, random_state=0)
    demo = "".join(f"Q: {train[int(i)]['question']}\nA: {clean(train[int(i)]['answer'])[0]}\n\n" for i in order)
    questions, answers = test["question"], test["answer"]
    if a.max_samples:
        questions, answers = questions[:a.max_samples], answers[:a.max_samples]
    prompts = [U.build_chat_prompt(INSTRUCTION + demo + f"Q: {q}", a.model, tok) for q in questions]
    gold = [clean(s)[1] for s in answers]
    ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]   # the chat template adds BOS
    print("[prep] prompt tail:", repr(tok.decode(ids[0][-40:])), flush=True)
    print(f"[prep] {len(ids)} questions, {a.shots} shots, prompt mean {sum(map(len, ids)) / len(ids):.0f} tokens", flush=True)
    if a.dry_run:
        return
    runs = [("full", 1.0)] if "full" in methods else []
    runs += [(m, float(r)) for r in a.ratios.split(",") for m in methods if m != "full"]

    paths, done, fh, lock = {}, {}, {}, threading.Lock()
    for m, r in runs:
        d = run_dir(out_root, a.model, m, r)
        os.makedirs(d, exist_ok=True)
        paths[m, r] = os.path.join(d, "test.jsonl")
        done[m, r] = {json.loads(l)["idx"] for l in open(paths[m, r])} if os.path.exists(paths[m, r]) else set()
        fh[m, r] = open(paths[m, r], "a")
    pending = [(i, m, r) for i in range(len(ids)) for m, r in runs if i not in done[m, r]]
    print(f"[gsm8k] {len(pending)} generations to run", flush=True)
    if not pending:
        return

    ctx = mp.get_context("spawn")
    jobs, out_q = ctx.Queue(maxsize=256), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(g, a, model_path, jobs, out_q)) for g in a.gpus.split(",") if g != ""]
    for p in procs:
        p.start()

    def collector():
        live = len(procs)
        while live:
            item = out_q.get()
            if item is None:
                live -= 1; continue
            idx, m, r, res = item
            with lock:
                if "error" in res:
                    print(f"[gsm8k] ERROR {m} r{r:g} question {idx}: {res['error']}", flush=True)
                    continue
                p = number(res["pred"])
                fh[m, r].write(json.dumps(dict(idx=idx, gold=gold[idx], answer=p, correct=same(p, gold[idx]), **res)) + "\n")
                fh[m, r].flush()
                done[m, r].add(idx)
                if len(done[m, r]) == len(ids):
                    fh[m, r].close()
                    rows = [json.loads(l) for l in open(paths[m, r])]
                    print(f"[gsm8k] {a.model} {m} r{r:g}: accuracy {100 * sum(x['correct'] for x in rows) / len(rows):.2f}, "
                          f"mean generation {sum(x['gen_len'] for x in rows) / len(rows):.0f} tokens, "
                          f"{sum(x['hit_cap'] for x in rows)} hit the cap", flush=True)

    th = threading.Thread(target=collector, daemon=True)
    th.start()
    for i, m, r in pending:
        jobs.put((i, m, r, ids[i]))
    for _ in procs:
        jobs.put(None)
    for p in procs:
        p.join()
    th.join(timeout=60)
    print("[gsm8k] done", flush=True)


if __name__ == "__main__":
    main()
