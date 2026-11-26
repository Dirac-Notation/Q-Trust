"""NACL (ACL 2024) selection: top-k by the proxy-token score plus random eviction.

The kept set is the recent tail, the top-k keys by score, and keys sampled without replacement from the rest with
probability Softmax(score), using a different seed per layer and head (paper Algorithm 1; the official code applies
softmax to the raw summed attention in the same way). `random_frac` is the sampled share of the budget left after the recent
tail. With random_frac = 0 this is exactly TokenSelector.
"""
from typing import Optional

import torch

from .token import TokenSelector


class NaclSelector(TokenSelector):
    def __init__(self, budgets, recent_budget=16, random_frac=0.0, seed=0):
        super().__init__(budgets, recent_budget=recent_budget, n_sink=0)
        self.random_frac = float(random_frac)
        self.seed = int(seed)

    def _select_impl(self, layer_idx: int, scores: torch.Tensor, seq_len_k: int, total_budget: int) -> Optional[torch.Tensor]:
        head_len = seq_len_k - self.recent_budget
        select_budget = min(max(0, total_budget - self.recent_budget), head_len)
        k_rand = int(round(select_budget * self.random_frac))
        k_top = select_budget - k_rand
        if k_rand == 0:
            return super()._select_impl(layer_idx, scores, seq_len_k, total_budget)
        batch, heads, _ = scores.shape
        seg = scores[:, :, :head_len]
        out = torch.zeros(batch, heads, select_budget, dtype=torch.long, device=scores.device)
        for b in range(batch):
            for h in range(heads):
                s = seg[b, h]
                top = s.topk(k_top).indices if k_top > 0 else torch.empty(0, dtype=torch.long, device=s.device)
                mask = torch.ones(head_len, dtype=torch.bool, device=s.device)
                mask[top] = False
                rest = mask.nonzero(as_tuple=True)[0]
                p = torch.softmax(s[rest].double(), dim=0).float().clamp_min(1e-12).cpu()
                g = torch.Generator().manual_seed(self.seed + 1000 * layer_idx + h)
                drawn = rest[torch.multinomial(p, k_rand, replacement=False, generator=g).to(s.device)]
                out[b, h] = torch.cat([top, drawn]).sort().values
        return self._attach_recent_tail(out, head_len, seq_len_k, self.recent_budget)
