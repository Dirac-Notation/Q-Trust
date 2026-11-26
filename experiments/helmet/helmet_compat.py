"""Use HELMET's own data loading and prompt tokenization with transformers v5.

- HELMET's model_utils.py cannot be imported here: its `from transformers import set_seed` pulls in
  trainer_utils -> peft, and current peft releases do not load with transformers v5. `format_chat` and `tokenize`
  are therefore taken verbatim from HELMET's source (parsed with ast and executed on their own).
- The Hub repo `xingkunliuxtracta/nlu_evaluation_data` used by HELMET's ICL NLU task has been deleted. It was the
  migrated copy of the canonical `nlu_evaluation_data` loading script, so that one name is routed to the canonical
  script from Hugging Face datasets 2.4.0 (it reads the same GitHub CSV). See README.md for the download.
- `load_dataset("narrativeqa")` (the legacy name without a namespace) is rejected by current huggingface_hub; it is
  the same Hub repo as `deepmind/narrativeqa`, so it is routed there.
"""
import ast
import os
import sys
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HELMET_DIR = os.environ.get("HELMET_DIR", os.path.join(ROOT, "data", "HELMET"))
NLU_SCRIPT = os.environ.get("HELMET_NLU_SCRIPT", os.path.join(ROOT, "data", "nlu_evaluation_data.py"))


def load_helmet(helmet_dir=HELMET_DIR, nlu_script=NLU_SCRIPT):
    """Returns (HELMET's data module, format_chat, tokenize) and changes the working directory to the HELMET checkout,
    because HELMET's configs refer to its data files by relative paths."""
    if not os.path.exists(os.path.join(helmet_dir, "data.py")):
        raise SystemExit(f"HELMET checkout not found at {helmet_dir} (set HELMET_DIR or --helmet_dir, see README.md)")
    os.chdir(helmet_dir)
    if helmet_dir not in sys.path:
        sys.path.insert(0, helmet_dir)
    import data as helmet_data
    routes = {"xingkunliuxtracta/nlu_evaluation_data": nlu_script, "narrativeqa": "deepmind/narrativeqa"}
    orig = helmet_data.load_dataset

    def load(path, *a, **kw):
        if path == "xingkunliuxtracta/nlu_evaluation_data" and not os.path.exists(nlu_script):
            raise SystemExit(f"NLU loading script not found at {nlu_script} (set HELMET_NLU_SCRIPT, see README.md)")
        return orig(routes.get(path, path), *a, **kw)

    helmet_data.load_dataset = load
    tree = ast.parse(open(os.path.join(helmet_dir, "model_utils.py")).read())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("format_chat", "tokenize")]
    from transformers import PreTrainedTokenizer
    ns = {"Any": Any, "Dict": Dict, "List": List, "Optional": Optional, "PreTrainedTokenizer": PreTrainedTokenizer}
    exec(compile(ast.Module(body=fns, type_ignores=[]), "helmet_model_utils", "exec"), ns)
    return helmet_data, ns["format_chat"], ns["tokenize"]


def read_config(helmet_dir, name):
    """HELMET's configs/<name>_short.yaml (8K to 64K) -> (settings, [(dataset, input length, generation length,
    test file, demo file)]). The files are flat `key: value` lists, so no YAML parser is needed."""
    cfg = {}
    for line in open(os.path.join(helmet_dir, "configs", f"{name}_short.yaml")):
        if ":" in line:
            k, v = line.split(":", 1)
            cfg[k.strip()] = v.strip().strip("'")
    n = len(cfg["datasets"].split(","))
    col = lambda k: (cfg[k].split(",") + [""] * n)[:n]
    rows = list(zip(cfg["datasets"].split(","), [int(x) for x in cfg["input_max_length"].split(",")],
                    [int(x) for x in col("generation_max_length")], col("test_files"), col("demo_files")))
    flag = lambda k, d: cfg.get(k, d).lower() == "true"
    settings = dict(chat=flag("use_chat_template", "false"), stop_nl=flag("stop_new_line", "false"),
                    shots=int(cfg.get("shots", 2)), max_test=int(cfg.get("max_test_samples", 100)))
    return settings, rows
