"""Nexus Sampling block selection (arXiv 2606.23961, Sec. 2.3), prefill eviction.

The sink block (block 0) and the recent tail are kept unconditionally; the rest of the token budget goes to whole
blocks chosen by the n-averaged weighted reservoir priority  pi_j = (1/n) sum_i u_ij^(1/w_j),  u ~ U(0, 1), n = 5,
top-K by pi (Eq. 6). w_j is the block weight from scorers/nexus.py (constant over the block's tokens). The priority is
computed in log space (log pi_j = logsumexp_i(log u_ij / w_j) - log n), which ranks exactly like Eq. 6 without
underflow. The token budget rarely divides into blocks; the last chosen block is cut to fill it exactly, so every
method keeps the same number of tokens. reservoir=False ranks blocks by w_j (deterministic top-K) instead.
A fixed seed per layer: KV heads with the same scores (head-averaged scoring) make the same choice.
"""
import math
from typing import Optional

import torch

from .token import TokenSelector


class NexusSelector(TokenSelector):
    def __init__(self, budgets, recent_budget=16, block=32, n_avg=5, sink_block=True, reservoir=True, seed=0):
        super().__init__(budgets, recent_budget=recent_budget, n_sink=0)
        self.block, self.n_avg = int(block), int(n_avg)
        self.sink_block, self.reservoir, self.seed = bool(sink_block), bool(reservoir), int(seed)

    def _select_impl(self, layer_idx: int, scores: torch.Tensor, seq_len_k: int, total_budget: int) -> Optional[torch.Tensor]:
        batch, heads, _ = scores.shape
        b = self.block
        head_len = seq_len_k - self.recent_budget
        sink = min(b, head_len) if self.sink_block else 0
        budget = min(max(0, total_budget - self.recent_budget - sink), max(0, head_len - sink))
        starts = torch.arange(sink, head_len, b, device=scores.device)                  # candidate blocks
        ends = (starts + b).clamp_max(head_len)
        out = torch.empty(batch, heads, sink + budget, dtype=torch.long, device=scores.device)
        for bi in range(batch):
            for h in range(heads):
                w = scores[bi, h, starts].double()
                if self.reservoir:
                    gen = torch.Generator().manual_seed(self.seed + 1000 * layer_idx)
                    u = torch.rand(len(starts), self.n_avg, generator=gen, dtype=torch.float64).clamp_min(1e-300)
                    pr = torch.logsumexp(u.log() / w.cpu().clamp_min(1e-300)[:, None], dim=1) - math.log(self.n_avg)
                    order = pr.argsort(descending=True).to(scores.device)
                else:
                    order = w.argsort(descending=True)
                keep, left = [torch.arange(sink, device=scores.device)], budget
                for j in order.tolist():
                    if left <= 0:
                        break
                    s0, e0 = int(starts[j]), int(ends[j])
                    take = min(left, e0 - s0)
                    keep.append(torch.arange(s0, s0 + take, device=scores.device)); left -= take
                out[bi, h] = torch.cat(keep).sort().values
        return self._attach_recent_tail(out, head_len, seq_len_k, self.recent_budget)
