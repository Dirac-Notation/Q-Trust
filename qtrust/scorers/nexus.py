"""Nexus Sampling scoring (arXiv 2606.23961, Sec. 2.2), prefill eviction.

No official code exists; this follows the paper's equations:
  S_hat = rownorm(BlockSum_b(softmax(Q K^T / sqrt(D))))       Q = the last W (= 16) queries, causal
  a     = (1/W) sum_q S_hat[q]                                  direct term, each window query an equal vote  (Eq. 1, 3)
  C <- C + gamma_q S_hat[q],  gamma_q = 1 + <S_hat[q], C>       walk over H (= 3) window rows, C starts at 0 (Eq. 4)
  c~    = C / ||C||_1,   s = a + lambda c~   (lambda = 0.5)                                                  (Eq. 2)
  w_j   = s_j + eps_tie * j / (N_k - 1)      (eps_tie = 1e-6)                                                (Eq. 5)
Block size b = 32. The paper scores "on head-averaged representations"; we read this as averaging the attention
probabilities over all query heads (head_avg=True, one block ranking shared by every KV head). head_avg=False keeps
one ranking per KV head (attention averaged over the query heads of its GQA group). The paper does not say which
window rows feed the walk; we use the last H rows in time order. The per-token score returned here is the weight of
the token's block; block selection (forced sink block + weighted reservoir) is selectors/nexus.py.
"""
import torch

from .base import Scorer


class NexusScorer(Scorer):
    def __init__(self, num_key_value_heads, window=16, block=32, walk=3, lam=0.5, head_avg=True, eps_tie=1e-6):
        super().__init__(num_key_value_heads)
        self.window, self.block, self.walk = int(window), int(block), int(walk)
        self.lam, self.head_avg, self.eps_tie = float(lam), bool(head_avg), float(eps_tie)

    def score_keys(self, query, key, num_kv):
        B, H, Sq, d = query.shape
        N = key.shape[2]
        g = H // num_kv
        W = min(self.window, Sq)
        q = query[:, :, -W:, :].float().reshape(B, num_kv, g * W, d)          # GQA groups stay with their KV head
        logits = torch.matmul(q, key.float().transpose(-1, -2)) * (d ** -0.5)   # [B, num_kv, g*W, N]
        pos = torch.arange(N - W, N, device=query.device).repeat(g)          # absolute position of each window row
        logits = logits.masked_fill(torch.arange(N, device=query.device)[None, :] > pos[:, None], float("-inf"))
        P = torch.softmax(logits, dim=-1).view(B, num_kv, g, W, N).mean(2)  # [B, num_kv, W, N]
        if self.head_avg:
            P = P.mean(1, keepdim=True)                                      # [B, 1, W, N]
        b = self.block
        Nk = (N + b - 1) // b
        if Nk * b > N:
            P = torch.nn.functional.pad(P, (0, Nk * b - N))
        S = P.view(*P.shape[:-1], Nk, b).sum(-1)                             # BlockSum
        S = S / S.sum(-1, keepdim=True).clamp_min(1e-30)                    # rownorm
        a = S.mean(-2)                                                       # [B, h, Nk]
        C = torch.zeros_like(a)
        for r in range(max(0, W - self.walk), W):                            # last H window rows, in time order
            row = S[..., r, :]
            gamma = 1.0 + (row * C).sum(-1, keepdim=True)
            C = C + gamma * row
        c = C / C.sum(-1, keepdim=True).clamp_min(1e-30)
        w = a + self.lam * c
        if Nk > 1:
            w = w + self.eps_tie * torch.arange(Nk, device=w.device, dtype=w.dtype) / (Nk - 1)
        tok = w.repeat_interleave(b, dim=-1)[..., :N]                        # every token carries its block's weight
        return tok.expand(B, num_kv, N).contiguous()
