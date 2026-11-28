"""The Triton path of Q-Trust must reproduce a plain PyTorch computation of the same scores.

    python tests/test_kernel_vs_reference.py          (needs a CUDA GPU with Triton)

Random bf16 queries/keys with GQA. The kernel side is exactly what qtrust/compress.py runs: the row LSE from the
FlashAttention-2 call, the first hop (kernels.window_score), the query weights of QTrustScorer, and the second hop
(kernels.hop2_score). The reference side recomputes every attention row with a softmax in fp32.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qtrust.kernels import hop2_score, window_score
from qtrust.scorers.twohop import QTrustScorer


def attention_rows(q, k, t0, t1, scale):
    """Causal attention probabilities of query rows [t0, t1) to all N keys: [H, t1 - t0, N] fp32."""
    H, N, _ = q.shape
    kk = k.repeat_interleave(H // k.shape[0], dim=0)
    logits = torch.matmul(q[:, t0:t1].float(), kk.float().transpose(-1, -2)) * scale
    rows = torch.arange(t0, t1, device=q.device)[:, None]
    logits = logits.masked_fill(torch.arange(N, device=q.device)[None, :] > rows, float("-inf"))
    return torch.softmax(logits, dim=-1)


def reference_scores(q, k, window, tau, scale, block=256):
    """score(i) = sum_q w(q) A(q, i) with Eq. 6 weights: w(q) ∝ 1 for the last `window` queries and s(q) for the
    others; document queries with w(q) < tau / N are dropped (the request rows are always kept).
    q [H, N, D], k [KV, N, D]."""
    H, N, _ = q.shape
    KV = k.shape[0]
    G = H // KV
    s = attention_rows(q, k, N - window, N, scale).view(KV, G, window, N).sum(dim=(1, 2))      # first hop
    raw = s.clone()
    raw[:, N - window:] = 1.0
    w = raw / raw.sum(dim=-1, keepdim=True)
    if tau > 0:
        keep = w >= tau / N
        keep[:, N - window:] = True
        w = w * keep
    score = torch.zeros(KV, N, device=q.device)
    for t0 in range(0, N, block):                                                               # second hop
        t1 = min(t0 + block, N)
        A = attention_rows(q, k, t0, t1, scale).view(KV, G, t1 - t0, N)
        score += torch.einsum("kq,kgqn->kn", w[:, t0:t1], A)
    return score


def select(score, budget, recent=16):
    N = score.shape[-1]
    top = score[:, : N - recent].topk(budget - recent, dim=-1).indices
    return [set(t.tolist()) | set(range(N - recent, N)) for t in top]


def run(N, H=32, KV=8, D=128, tau=1.0, window=16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(1, H, N, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(1, KV, N, D, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(1, KV, N, D, device="cuda", dtype=torch.bfloat16, generator=g)
    scale = D ** -0.5
    G = H // KV
    _, lse = torch.ops.aten._scaled_dot_product_flash_attention(
        q, k.repeat_interleave(G, 1), v.repeat_interleave(G, 1), 0.0, True, False, scale=scale)[:2]
    scorer = QTrustScorer(KV, observation_window=window, skip=tau)
    scorer.set_first_hop(window_score(q, k, lse, scale, window=window))
    fast = hop2_score(q, k, lse, scorer._w, scale, qidx=scorer.query_indices())[0]
    ref = reference_scores(q[0], k[0], window, tau, scale)
    rel = ((fast - ref).abs().max() / ref.abs().max()).item()
    a, b = select(ref, 128), select(fast, 128)
    overlap = sum(len(x & y) for x, y in zip(a, b)) / (KV * 128)
    print(f"N={N:6d} tau={tau}: max rel. error {rel:.2e}, kept-key overlap {overlap:.4f}")
    assert rel < 1e-3 and overlap > 0.99


if __name__ == "__main__":
    for N in (1000, 4096):
        for tau in (0.0, 1.0):
            run(N, tau=tau)
    print("OK")
