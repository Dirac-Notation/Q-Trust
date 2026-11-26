"""LLM-judge scoring of the HELMET datasets that HELMET scores with a model: Multi-LexSum (Summ) and NarrativeQA
(LongQA). InfiniteBench Sum is also supported (--datasets infbench_sum) but is not part of Table F.1.

Judge prompts, JSON parsing and score formulas are HELMET's, taken unchanged from its scripts/eval_gpt4_summ.py and
scripts/eval_gpt4_longqa.py (parsed with ast, since those modules import model_utils, which does not load with
transformers v5). Only the judge model differs: HELMET calls gpt-4o-2024-05-13 at temperature 0.1; here the judge is
selected with --judge, and each judge runs with its API's default sampling settings.
  --judge claude  (default)  Anthropic Messages API, official `anthropic` SDK, key from ANTHROPIC_API_KEY,
                             model --model (default claude-sonnet-5-5).
  --judge claude-cli         Claude Code CLI in headless mode (`claude -p`, logged in with `claude`): the same
                             Claude model, billed to the usage limit of your Claude subscription instead of an API
                             key. When the limit is reached the run stops; rerun after the reset to resume.
  --judge gemini             Gemini API, official `google-genai` SDK, key from GEMINI_API_KEY,
                             model --model (default gemini-3.8-flash, default thinking level).

Batching: items that share a HELMET template are graded several per call (fluency 10, recall and precision 5,
NarrativeQA 10). The rubric is sent once, then the items, with an instruction to grade each on its own and end with
one JSON list. An item whose batched reply is missing or malformed is re-asked alone with HELMET's original prompt
(up to --retries times), so every method ends up scored on the same items. --single sends one HELMET prompt per item.

    export ANTHROPIC_API_KEY=...
    python experiments/helmet/judge.py --smoke                                  # 3 sanity prompts
    python experiments/helmet/judge.py --models llama3-8b,qwen2,mistral-7b-v03  # every result not judged yet
    python experiments/helmet/judge.py --judge gemini --files <HELMET result json> ...

Writes <result>.<tag>.json next to each result file, tag = claude | claude-cli | gemini (+ "_single" with --single), with the
per-sample judge scores and averaged_metrics judge-f1 / judge-recall / judge-precision / judge-fluency (Summ) or
judge-score (NarrativeQA: mean of fluency x correctness, 0 to 3), plus judge-n (items scored).
Every reply is cached in <output_dir>/judge_cache.jsonl keyed by (judge, model, attempt, prompt): when a run stops
(rate limits that do not clear, network loss), rerunning the same command resumes from the cache.
"""
import argparse
import ast
import glob
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_MODEL = {"claude": "claude-sonnet-5-5", "claude-cli": "claude-sonnet-5-5", "gemini": "gemini-3.8-flash"}
JUDGE_SUFFIXES = tuple(f".{b}{s}.json" for b in DEFAULT_MODEL for s in ("", "_single"))
BLOCKED = "__BLOCKED__"            # the judge declined the prompt; deterministic for a prompt, so never re-asked
H = {}                             # HELMET's judge prompts and parsers (load_helmet_judges)
_lock = threading.Lock()


class JudgeStop(RuntimeError):
    pass


class ClaudeJudge:
    """Anthropic Messages API. The client reads ANTHROPIC_API_KEY and retries rate limits and server errors itself."""
    name = "claude"

    def __init__(self, model):
        import anthropic
        self.sdk = anthropic
        self.client = anthropic.Anthropic(max_retries=6)
        self.model = model

    def __call__(self, prompt):
        r = self.client.messages.create(model=self.model, max_tokens=16000,
                                        messages=[{"role": "user", "content": prompt}])
        if r.stop_reason == "refusal":
            return BLOCKED, r.model
        return "".join(b.text for b in r.content if b.type == "text"), r.model

    def classify(self, e):
        """'retry' (rate limit, server, connection), 'skip' (request rejected), None (stop: key, model, ...)."""
        a = self.sdk
        if isinstance(e, a.RateLimitError):
            return "retry"
        if isinstance(e, a.BadRequestError):
            return "skip"
        if isinstance(e, a.APIStatusError):
            return "retry" if e.status_code >= 500 else None
        if isinstance(e, a.APIConnectionError):
            return "retry"
        return None


class CLIError(RuntimeError):
    pass


class ClaudeCLIJudge:
    """Claude Code CLI, headless (`claude -p`): no tools, no saved session, a short neutral system prompt in place of
    the CLI's own. Uses the usage limit of the logged-in Claude subscription."""
    name = "claude-cli"
    SYSTEM = "You are a careful evaluator. Follow the instructions in the message and answer only in the requested format."

    def __init__(self, model):
        import shutil
        if shutil.which("claude") is None:
            raise SystemExit("--judge claude-cli needs the Claude Code CLI (`claude`) on PATH, logged in")
        self.model = model

    def __call__(self, prompt):
        import subprocess
        cmd = ["claude", "-p", prompt, "--model", self.model, "--output-format", "json", "--no-session-persistence",
               "--tools", "", "--system-prompt", self.SYSTEM]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        except subprocess.TimeoutExpired:
            raise CLIError("claude -p timed out after 1800 s")
        try:
            env = json.loads(p.stdout)
        except json.JSONDecodeError:
            raise CLIError((p.stderr or p.stdout or f"exit code {p.returncode}").strip()[-300:])
        if env.get("is_error") or not env.get("result"):
            raise CLIError(str(env.get("result") or env.get("subtype") or "empty reply")[-300:])
        return env["result"], self.model

    def classify(self, e):
        """Usage limit, overload and transient CLI failures are retried; the run stops if they do not clear."""
        return "retry" if isinstance(e, CLIError) else None


class GeminiJudge:
    """Gemini API (google-genai). Key from GEMINI_API_KEY."""
    name = "gemini"
    BLOCK_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}

    def __init__(self, model):
        from google import genai
        from google.genai import errors
        self.errors = errors
        self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.model = model

    def __call__(self, prompt):
        r = self.client.models.generate_content(model=self.model, contents=prompt)
        feedback = getattr(r, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            return BLOCKED, self.model
        cands = getattr(r, "candidates", None) or []
        if cands and getattr(cands[0].finish_reason, "name", None) in self.BLOCK_REASONS:
            return BLOCKED, self.model
        return r.text or "", self.model

    def classify(self, e):
        if isinstance(e, self.errors.APIError):
            code = e.code or 0
            if code == 429 or code >= 500:
                return "retry"
            if code == 400:
                return "skip"
        return None


def load_helmet_judges(helmet_dir):
    """String constants (the judge prompts) and parse_json / parse_output of HELMET's two judge scripts."""
    for fname, prefix in (("eval_gpt4_summ.py", "summ_"), ("eval_gpt4_longqa.py", "qa_")):
        tree = ast.parse(open(os.path.join(helmet_dir, "scripts", fname)).read())
        keep = [n for n in tree.body if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                                         and isinstance(n.value.value, str))
                or (isinstance(n, ast.FunctionDef) and n.name in ("parse_json", "parse_output"))]
        local = {"re": re, "json": json}
        exec(compile(ast.Module(body=keep, type_ignores=[]), fname, "exec"), local)
        H.update({prefix + k: v for k, v in local.items() if k not in ("re", "json", "__builtins__")})


class Cache:
    def __init__(self, path):
        self.path, self.d = path, {}
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                self.d[r["key"]] = r["reply"]

    def get(self, key):
        return self.d.get(key)

    def put(self, key, record):
        with _lock:
            self.d[key] = record["reply"]
            with open(self.path, "a") as f:
                f.write(json.dumps(dict(key=key, **record)) + "\n")


def ask(judge, prompt, cache, attempt=0):
    """One judge reply ("" if the API rejected the request); BLOCKED if the judge declined. Raises JudgeStop when the
    API keeps failing, so the run stops and a rerun resumes from the cache."""
    key = hashlib.sha256(f"{judge.name}:{judge.model}\n{attempt}\n{prompt}".encode()).hexdigest()
    hit = cache.get(key)
    if hit is not None:
        return hit
    reply = served = None
    for wait in (0, 30, 120, 300):
        time.sleep(wait)
        try:
            reply, served = judge(prompt)
            break
        except Exception as e:
            kind = judge.classify(e)
            if kind is None:
                raise
            print(f"[judge] {type(e).__name__}: {str(e)[:200]}", flush=True)
            if kind == "skip":
                return ""
    if reply is None:
        raise JudgeStop("the judge API kept failing (rate limit or server errors); rerun the command to resume")
    cache.put(key, dict(judge=judge.name, model=judge.model, served_by=served, reply=reply))
    return reply


def ask_parsed(judge, prompt, cache, parse, ok, retries):
    for attempt in range(retries + 1):
        reply = ask(judge, prompt, cache, attempt)
        if reply == BLOCKED:
            return None
        r = parse(reply)
        if r is not None and ok(r):
            return r
    return None


def split_template(t):
    """HELMET judge prompt = rubric/examples + 'Now, read ...' instruction + item fields. Returns (rubric, instruction,
    item template) with the format escapes of the fixed parts undone."""
    i = t.rfind("Now, ") if "Now, " in t else t.rfind("Now ")
    j = t.find("\n\n", i)
    un = lambda s: s.replace("{{", "{").replace("}}", "}")
    return un(t[:i]), un(t[i:j]), t[j:].strip()


BATCH_NOTE = ("You will grade {n} independent items with the rubric above, one at a time. Judge every item on its own, "
              "exactly as if it were the only item: do not compare items with each other and do not let one item "
              "influence another's score. The instruction below applies to each item.\n\n{instruction}\n\n"
              "After assessing all items, end your reply with one JSON list containing one object per item, in item "
              "order, each with an \"item\" field (1 to {n}) plus the fields of the json format above.")


def ask_batch(judge, template, fields, cache, retries):
    """One judge call for several items that share a HELMET template; returns one parsed dict (or None) per item."""
    rubric, instruction, item_t = split_template(template)
    n = len(fields)
    body = "\n\n".join(f"### Item {k + 1}\n{item_t.format(**f)}" for k, f in enumerate(fields))
    prompt = f"{rubric}{BATCH_NOTE.format(n=n, instruction=instruction)}\n\n{body}\n"
    for attempt in range(retries + 1):
        reply = ask(judge, prompt, cache, attempt)
        if reply == BLOCKED:
            return [None] * n                 # one item trips the filter: the items are then asked one by one
        for m in reversed(re.findall(r"\[\s*\{.*?\}\s*\]", reply, re.DOTALL)):
            try:
                lst = json.loads(m)
            except json.JSONDecodeError:
                continue
            got = {int(x.get("item", -1)): x for x in lst if isinstance(x, dict)}
            if all(k + 1 in got for k in range(n)):
                return [got[k + 1] for k in range(n)]
    return [None] * n


def run_items(judge, template, fields, ok, parse, bs, cache, workers, retries):
    """Score every item of one HELMET template, `bs` items per call (bs = 1: HELMET's one prompt per item)."""
    chunks = [list(range(i, min(i + bs, len(fields)))) for i in range(0, len(fields), bs)]
    outs = [None] * len(fields)

    def do(ix):
        got = ask_batch(judge, template, [fields[i] for i in ix], cache, retries) if bs > 1 else [None] * len(ix)
        for i, r in zip(ix, got):
            outs[i] = (r if r is not None and ok(r)
                       else ask_parsed(judge, template.format(**fields[i]), cache, parse, ok, retries))

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(do, chunks))
    return outs


def judge_file(path, judge, cache, workers, retries, helmet_dir, single, out_path):
    res = json.load(open(path))
    data = res["data"]
    name = os.path.basename(path)
    if name.startswith("narrativeqa"):
        fields = [dict(question=d["question"], correct_answers=d["answer"], parsed_output=H["qa_parse_output"](d["output"]))
                  for d in data]
        ok = lambda r: "fluency" in r and "correctness" in r
        outs = run_items(judge, H["qa_judge_prompt"], fields, ok, H["qa_parse_json"], 1 if single else 10,
                         cache, workers, retries)
        for d, s in zip(data, outs):
            d["judge-scores"] = s
        sc = [s["fluency"] * s["correctness"] for s in outs if s is not None]
        res["averaged_metrics"]["judge-score"] = float(np.mean(sc)) if sc else None
        res["averaged_metrics"]["judge-n"] = len(sc)
    else:
        book = name.startswith("infbench_sum")
        kp = {}
        if book:
            for line in open(os.path.join(helmet_dir, "data", "infbench", "longbook_sum_eng_keypoints.jsonl")):
                r = json.loads(line); kp[r["id"]] = r["keypoints"]
        else:
            for line in open(os.path.join(helmet_dir, "data", "multi_lexsum", "multi_lexsum_val.jsonl")):
                r = json.loads(line); kp[r["id"]] = r["summary/short_keypoints"]
        sfx = "_book" if book else ""
        for d in data:
            d["keypoints"] = kp[d["id"]]
        P = H["summ_parse_json"]
        bs = (1, 1) if single else (10, 3 if book else 5)           # fluency / recall and precision items per call
        fo = run_items(judge, H[f"summ_fluency_prompt{sfx}"], [dict(text=d["output"].strip()) for d in data],
                       lambda r: "fluency" in r, P, bs[0], cache, workers, retries)
        ro = run_items(judge, H[f"summ_recall_prompt{sfx}"],
                       [dict(keypoints="\n".join(f"{i + 1}. {k}" for i, k in enumerate(d["keypoints"])),
                             summary=d["output"].strip()) for d in data],
                       lambda r: "recall" in r, P, bs[1], cache, workers, retries)
        po = run_items(judge, H[f"summ_precision_prompt{sfx}"],
                       [dict(expert_summary=d["answer"][0] if book else d["summary/long"], summary=d["output"].strip())
                        for d in data],
                       lambda r: "precision" in r and "sentence_count" in r, P, bs[1], cache, workers, retries)
        for i, d in enumerate(data):                                  # HELMET's formulas
            f, r, p = fo[i], ro[i], po[i]
            if f is None or r is None or p is None:
                d["judge-scores"] = None
                continue
            rec = r["recall"] / len(d["keypoints"]) if len(d["keypoints"]) > 0 else 0
            prec = p["precision"] / p["sentence_count"] if p["sentence_count"] > 0 else 0
            f1 = f["fluency"] * 2 * (rec * prec) / (rec + prec) if rec + prec > 0 else 0
            d["judge-scores"] = dict(fluency=f["fluency"], recall=rec, precision=prec, f1=f1)
        ok_ = [d["judge-scores"] for d in data if d["judge-scores"] is not None]
        for k in ("recall", "precision", "fluency", "f1"):
            res["averaged_metrics"][f"judge-{k}"] = float(np.mean([s[k] for s in ok_])) if ok_ else None
        res["averaged_metrics"]["judge-n"] = len(ok_)
    res["judge"] = dict(backend=judge.name, model=judge.model, batched=not single,
                        prompts="HELMET scripts/eval_gpt4_summ.py, scripts/eval_gpt4_longqa.py")
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"[judge] {name} -> {os.path.basename(out_path)}: "
          + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                      for k, v in res["averaged_metrics"].items() if k.startswith("judge")), flush=True)


def smoke(judge, cache, helmet_dir):
    """The gold Multi-LexSum summary should get fluency 1 and a high recall; a repetitive one should get fluency 0."""
    d = json.loads(open(os.path.join(helmet_dir, "data", "multi_lexsum", "multi_lexsum_val.jsonl")).readline())
    gold, P = d["summary/short"], H["summ_parse_json"]
    t0 = time.time()
    f = ask_parsed(judge, H["summ_fluency_prompt"].format(text=gold), cache, P, lambda r: "fluency" in r, 1)
    print("fluency(gold) =", f, f"{time.time() - t0:.1f}s", flush=True)
    rep = " ".join([gold.split(". ")[0] + "."] * 6)
    print("fluency(repetitive) =", ask_parsed(judge, H["summ_fluency_prompt"].format(text=rep), cache, P,
                                              lambda r: "fluency" in r, 1), flush=True)
    kps = "\n".join(f"{i + 1}. {k}" for i, k in enumerate(d["summary/short_keypoints"]))
    r = ask_parsed(judge, H["summ_recall_prompt"].format(keypoints=kps, summary=gold), cache, P, lambda r: "recall" in r, 1)
    print("recall(gold) =", r, "of", len(d["summary/short_keypoints"]), "key points", flush=True)


def find_files(out_root, models, methods, lengths, budget, datasets):
    files = []
    for model in models:
        for m in methods:
            for L in lengths:
                for ds in datasets:
                    pat = os.path.join(out_root, model, f"{m}_{budget}", f"{ds}_*_in{L}_*.json")
                    files += sorted(f for f in glob.glob(pat) if not f.endswith(JUDGE_SUFFIXES))
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", choices=sorted(DEFAULT_MODEL), default="claude")
    ap.add_argument("--model", default=None, help="judge model id (default: claude-sonnet-5-5 / gemini-3.8-flash)")
    ap.add_argument("--files", nargs="*", default=None, help="HELMET result files (default: found under --output_dir)")
    ap.add_argument("--models", default="llama3-8b,qwen2,mistral-7b-v03")
    ap.add_argument("--methods", default="snapkv,qtrust,full")
    ap.add_argument("--lengths", default="8192,16384")
    ap.add_argument("--budget", default="1024")
    ap.add_argument("--datasets", default="multi_lexsum,narrativeqa", help="also: infbench_sum")
    ap.add_argument("--output_dir", default=os.environ.get("HELMET_OUTPUT", os.path.join(ROOT, "outputs", "helmet")))
    ap.add_argument("--helmet_dir", default=None, help="HELMET checkout (default: $HELMET_DIR or data/HELMET)")
    ap.add_argument("--cache", default=None, help="reply cache (default: <output_dir>/judge_cache.jsonl)")
    ap.add_argument("--workers", type=int, default=4, help="concurrent judge calls")
    ap.add_argument("--retries", type=int, default=2, help="re-asks of an unparseable reply")
    ap.add_argument("--single", action="store_true", help="one HELMET prompt per item instead of batches")
    ap.add_argument("--overwrite", action="store_true", help="re-judge files that already have a judge output")
    ap.add_argument("--smoke", action="store_true", help="three sanity prompts, then exit")
    ap.add_argument("--dry_run", action="store_true", help="list the files to judge, no API calls")
    a = ap.parse_args()
    out_root = os.path.abspath(a.output_dir)
    sys.path.insert(0, HERE)
    import helmet_compat as HC
    helmet_dir = os.path.abspath(a.helmet_dir or HC.HELMET_DIR)
    load_helmet_judges(helmet_dir)
    tag = a.judge + ("_single" if a.single else "")
    if a.files is None:
        files = find_files(out_root, a.models.split(","), a.methods.split(","), a.lengths.split(","), a.budget,
                           a.datasets.split(","))
    else:
        files = [os.path.abspath(f) for f in a.files]
    todo = [(f, f[:-len(".json")] + f".{tag}.json") for f in files]
    todo = [(f, o) for f, o in todo if a.overwrite or not os.path.exists(o)]
    print(f"[judge] {a.judge} ({a.model or DEFAULT_MODEL[a.judge]}): {len(todo)} of {len(files)} files to judge",
          flush=True)
    if a.dry_run:
        print("\n".join(f for f, _ in todo))
        return
    if not todo and not a.smoke:
        return
    model = a.model or DEFAULT_MODEL[a.judge]
    judge = {"claude": ClaudeJudge, "claude-cli": ClaudeCLIJudge, "gemini": GeminiJudge}[a.judge](model)
    os.makedirs(out_root, exist_ok=True)
    cache = Cache(a.cache or os.path.join(out_root, "judge_cache.jsonl"))
    try:
        if a.smoke:
            smoke(judge, cache, helmet_dir)
            return
        for f, o in todo:
            judge_file(f, judge, cache, a.workers, a.retries, helmet_dir, a.single, o)
    except JudgeStop as e:
        raise SystemExit(f"[judge] stopped: {e}")
    print("[judge] done", flush=True)


if __name__ == "__main__":
    main()
