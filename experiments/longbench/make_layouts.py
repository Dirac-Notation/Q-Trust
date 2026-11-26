"""Prompt layouts for the stress test of Appendix D (six LongBench QA tasks, Table D.1).

  instruction_last : a format instruction after the question, so the question leaves the last 16 tokens.
  question_first   : the question moved before the document; the instruction after the document and "Answer:" stay
                     at the end ("answer the following question" becomes "answer the question above").
Everything else in each prompt is unchanged. Reads datasets/longbench/<task>.jsonl (datasets/make_longbench_dataset.py)
and writes datasets/longbench_layouts/<layout>/<task>.jsonl, which longbench.py reads with --longbench_dir.

    python experiments/longbench/make_layouts.py [--check_model llama3-8b]
--check_model asserts that, after the chat template of that model, the question is outside the last 16 tokens of every
instruction_last prompt.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.common import chdir_root

QA = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique"]
FORMAT = ("Respond with only the answer, as briefly as possible. Do not explain your answer, do not repeat the question, "
          "and do not add any other words.")


def layouts(prompt):
    qs, an = prompt.rfind("Question:"), prompt.rfind("Answer:")
    assert 0 <= qs < an and prompt[an:].strip() == "Answer:", prompt[-80:]
    pre, q = prompt[:qs], prompt[qs:an].rstrip()
    instruction_last = f"{pre}{q}\n\n{FORMAT}\nAnswer:"
    rest = pre.rstrip().replace("answer the following question", "answer the question above")
    question_first = f"{q}\n\n{rest}\n\nAnswer:"
    return {"instruction_last": instruction_last, "question_first": question_first}, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="datasets/longbench"); ap.add_argument("--out", default="datasets/longbench_layouts")
    ap.add_argument("--check_model", default=None, help="model shortname whose chat template is used for the check")
    a = ap.parse_args()
    chdir_root()
    tok = None
    if a.check_model:
        from transformers import AutoTokenizer
        from utils import build_chat_prompt
        tok = AutoTokenizer.from_pretrained(json.load(open("config/model2path.json"))[a.check_model])
    for name in ("instruction_last", "question_first"):
        os.makedirs(f"{a.out}/{name}", exist_ok=True)
    for ds in QA:
        rows = [json.loads(l) for l in open(f"{a.src}/{ds}.jsonl", encoding="utf-8")]
        out = {"instruction_last": [], "question_first": []}
        tail_min = None
        for r in rows:
            variants, q = layouts(r["input_prompt"])
            for name, p in variants.items():
                out[name].append(dict(r, input_prompt=p))
            if tok is not None:
                full = build_chat_prompt(variants["instruction_last"], a.check_model, tok, ds)
                after = full[full.rfind(q) + len(q):]
                n = len(tok(after, add_special_tokens=False).input_ids)
                tail_min = n if tail_min is None else min(tail_min, n)
        for name, rs in out.items():
            with open(f"{a.out}/{name}/{ds}.jsonl", "w", encoding="utf-8") as f:
                for r in rs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{ds}: {len(rows)} prompts" + ("" if tail_min is None else f", min tokens after the question {tail_min}"))
        if tail_min is not None:
            assert tail_min >= 16, ds


if __name__ == "__main__":
    main()
