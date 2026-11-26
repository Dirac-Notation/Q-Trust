"""Lookahead Q-Cache (LAQ++; Wang et al., EMNLP 2025; official code github.com/noforit/Lookahead_Q-Cache) on this engine.

`compression_method="laq"` (driven from the `model.generate` wrapper in compress.py):
  1. full prefill without eviction, keeping the last max(laq_w1, laq_w2) post-RoPE queries of every layer;
  2. stage 1: SnapKV (window laq_w1, max pooling laq_pool) shrinks a copy of the cache to the budget;
  3. greedy pseudo decoding of up to `laq_steps` tokens on that copy, keeping each step's queries;
  4. stage 2: the last laq_w2 prompt queries and the pseudo queries score the FULL prompt keys (softmax over the
     prompt keys, summed, max pooling laq_pool); the top (budget - laq_w2) plus the last laq_w2 tokens are kept
     (laq_w2 = 8 is LAQ++, the official default);
  5. decoding restarts from the full-prefill first token on that cache (the pseudo tokens are discarded).
Defaults follow the official run_LAQ.sh (w1 32, w2 8, 8 steps, max pooling 7). Selection is per KV head with scores
summed over the GQA group, like every other method in this engine. The full cache is held until stage 2, which is
why LAQ++ needs about twice the memory of Q-Trust beyond the model weights (experiments/cost/ttft_memory.py).
"""
import torch
import torch.nn.functional as F

from .compress import CompressedCache, repeat_kv


def _score(q, qpos, k, scaling):
    """q [B, H, nq, hd] at absolute positions qpos [nq]; k [B, kv, N, hd] -> [B, kv, N] summed attention (fp32)."""
    B, H, nq, _ = q.shape
    kv, N = k.shape[1], k.shape[2]
    g = H // kv
    logit = torch.matmul(q.float(), repeat_kv(k, g).float().transpose(2, 3)) * scaling        # [B, H, nq, N]
    kpos = torch.arange(N, device=k.device).view(1, N)
    logit.masked_fill_((kpos > qpos.to(k.device).view(nq, 1)).view(1, 1, nq, N), float("-inf"))
    A = torch.softmax(logit, dim=-1)
    return A.view(B, kv, g, nq, N).sum(dim=(2, 3))


def _keep(scores, budget, recent, pool):
    """Top (budget - recent) of the max-pooled scores over [0, N - recent) plus the last `recent` tokens."""
    B, kv, N = scores.shape
    head = scores[..., : N - recent]
    if pool > 1:
        head = F.max_pool1d(head, kernel_size=pool, padding=pool // 2, stride=1)[..., : N - recent]
    top = head.topk(budget - recent, dim=-1).indices.sort(dim=-1).values
    tail = torch.arange(N - recent, N, device=scores.device).expand(B, kv, recent)
    return torch.cat([top, tail], dim=-1)


def _gathered(model, full, idx, seen):
    c = CompressedCache(model.config, None)
    for l, lyr in enumerate(full.layers):
        k, v = lyr.keys, lyr.values
        if idx is not None:
            gi = idx[l].to(k.device).unsqueeze(-1).expand(-1, -1, -1, k.size(-1))
            k, v = k.gather(2, gi), v.gather(2, gi)
        c.update(k, v, l)
    c._seen = seen
    return c


@torch.inference_mode()
def laq_prefill(model, input_ids, cfg, eos_ids, suppress_ids=()):
    """Returns (cache of `total_budget` tokens per KV head, first generated token id [1])."""
    budget = int(cfg["total_budget"])
    w1 = int(cfg.get("laq_w1") or 32)
    w2 = 8 if cfg.get("laq_w2") is None else int(cfg.get("laq_w2"))
    steps = int(cfg.get("laq_steps") or 8)
    pool = 7 if cfg.get("laq_pool") is None else int(cfg.get("laq_pool"))
    N = input_ids.shape[1]
    attn = [layer.self_attn for layer in model.model.layers]

    full = CompressedCache(model.config, None)
    full._q_capture, full._q_capture_last = {}, max(w1, w2)
    logits = model(input_ids=input_ids, past_key_values=full, use_cache=True, logits_to_keep=1).logits[:, -1, :]
    qp = {l: v[0] for l, v in full._q_capture.items()}
    full._q_capture = None
    if suppress_ids:
        logits[:, list(suppress_ids)] = float("-inf")
    id0 = logits.argmax(dim=-1)
    if N <= budget:
        return full, id0
    L = len(full.layers)

    # stage 1: SnapKV-compressed copy for the pseudo decoding
    idx1 = [_keep(_score(qp[l][:, :, -w1:], torch.arange(N - w1, N), full.layers[l].keys, attn[l].scaling),
                  budget, w1, pool) for l in range(L)]
    c1 = _gathered(model, full, idx1, N)
    c1._q_capture, c1._q_capture_last = {}, 1
    tok, n = id0, 0
    while True:
        nxt = model(input_ids=tok.view(1, 1), past_key_values=c1, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1)
        n += 1
        if int(nxt) in eos_ids or n == steps:
            break
        tok = nxt
    qd = {l: torch.cat(v, dim=2) for l, v in c1._q_capture.items()}
    del c1

    # stage 2: last w2 prompt queries + n pseudo queries re-score the full prompt keys
    idx2 = []
    for l in range(L):
        k = full.layers[l].keys
        q = torch.cat([qp[l][:, :, qp[l].shape[2] - w2:].to(k.device), qd[l].to(k.device)], dim=2)
        pos = torch.cat([torch.arange(N - w2, N), torch.arange(N, N + n)])
        idx2.append(_keep(_score(q, pos, k, attn[l].scaling), budget, w2, pool))
    return _gathered(model, full, idx2, N), id0


def laq_generate(model, generate_fn, kwargs):
    """`model.generate(**kwargs)` with the LAQ++ cache: same call contract and return value as the plain path."""
    ids = kwargs.pop("input_ids")
    am = kwargs.pop("attention_mask", None)
    N = ids.shape[1]
    eos = kwargs.get("eos_token_id", model.generation_config.eos_token_id)
    eos = set([eos] if isinstance(eos, int) else list(eos or []))
    min_len = int(kwargs.get("min_length") or 0)
    suppress = eos if (min_len > N or int(kwargs.get("min_new_tokens") or 0) > 0) else ()
    cache, id0 = laq_prefill(model, ids, model._kv_cfg, eos, suppress)
    seq = torch.cat([ids, id0.view(1, 1).to(ids.device)], dim=1)
    max_new = int(kwargs.pop("max_new_tokens"))
    if int(id0) in eos or max_new <= 1:
        return seq
    if am is not None:
        am = torch.cat([am, torch.ones_like(am[:, :1])], dim=1)
    if kwargs.get("min_new_tokens"):
        kwargs["min_new_tokens"] = max(0, int(kwargs["min_new_tokens"]) - 1)
    return generate_fn(input_ids=seq, attention_mask=am, past_key_values=cache, max_new_tokens=max_new - 1, **kwargs)
