# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Adapted from Token Merging (ToMe), https://github.com/facebookresearch/ToMe
# (tome/merge.py), which is licensed under the Creative Commons
# Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0).
# This file is therefore distributed under CC BY-NC 4.0, not under the MIT
# license that covers the rest of the PathSculpt repository.
#
# Modifications by the PathSculpt authors:
#   - the bipartite similarity is re-weighted by inverted importance scores
#     (knowledge-guided token merging, KTM);
#   - importance scores and an additive attention bias are merged alongside
#     the token features.
# --------------------------------------------------------

from typing import Callable, Optional, Tuple

import torch


def do_nothing(x, mode=None):
    return x


def bipartite_soft_matching(
    metric: torch.Tensor,
    r: int,
    weights: Optional[torch.Tensor] = None,
) -> Tuple[Callable, Callable]:
    """
    Importance-weighted bipartite soft matching.

    Args:
        metric: [B, N, C] token keys used for matching.
        r: number of tokens to remove (at most 50% of the tokens).
        weights: optional [B, N, 1] importance scores S^I. Tokens are matched on
            (k_src * w_src)^T (k_dst * w_dst) with w = S^I_max - S^I, so pairs of
            low-importance tokens are merged first.

    Returns:
        merge(x, mode) for [B, N, C] tensors and merge_attn_bias(bias, mode) for
        [B, H, N, N] additive attention biases.
    """
    t = metric.shape[1]
    r = min(r, t // 2)

    if r <= 0:
        return do_nothing, do_nothing

    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        if weights is not None:
            w = weights.max() - weights
            w_max = w.max()
            w = w / w_max if w_max > 0 else torch.ones_like(w)
            w_a, w_b = w[..., ::2, :], w[..., 1::2, :]
            scores = (a * w_a) @ (b * w_b).transpose(-1, -2)
        else:
            scores = a @ b.transpose(-1, -2)

        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        unm_idx = edge_idx[..., r:, :]  # unmerged source tokens
        src_idx = edge_idx[..., :r, :]  # merged source tokens
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

    def merge(x: torch.Tensor, mode="mean") -> torch.Tensor:
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        n, t1, c = src.shape
        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce=mode)
        return torch.cat([unm, dst], dim=1)

    def merge_attn_bias(attn_bias: Optional[torch.Tensor], mode="mean") -> Optional[torch.Tensor]:
        if attn_bias is None:
            return None
        n, h, s, _ = attn_bias.shape
        n_unm = unm_idx.shape[1]

        # rows
        src_rows, dst_rows = attn_bias[..., ::2, :], attn_bias[..., 1::2, :]
        unm = src_rows.gather(dim=-2, index=unm_idx[:, None].expand(n, h, n_unm, s))
        src = src_rows.gather(dim=-2, index=src_idx[:, None].expand(n, h, r, s))
        dst = dst_rows.scatter_reduce(-2, dst_idx[:, None].expand(n, h, r, s), src, reduce=mode)
        rows = torch.cat([unm, dst], dim=-2)

        # columns
        s_rows = rows.shape[-2]
        src_cols, dst_cols = rows[..., ::2], rows[..., 1::2]
        unm_c = unm_idx.squeeze(-1)[:, None, None, :]
        src_c = src_idx.squeeze(-1)[:, None, None, :]
        dst_c = dst_idx.squeeze(-1)[:, None, None, :]
        unm = src_cols.gather(dim=-1, index=unm_c.expand(n, h, s_rows, n_unm))
        src = src_cols.gather(dim=-1, index=src_c.expand(n, h, s_rows, r))
        dst = dst_cols.scatter_reduce(-1, dst_c.expand(n, h, s_rows, r), src, reduce=mode)
        return torch.cat([unm, dst], dim=-1)

    return merge, merge_attn_bias


def merge_wavg(
    merge: Callable,
    merge_attn_bias: Callable,
    x: torch.Tensor,
    attn_bias: Optional[torch.Tensor] = None,
    size: Optional[torch.Tensor] = None,
    weights: Optional[torch.Tensor] = None,
):
    """
    Merge tokens by a size-weighted average; importance scores are averaged the
    same way and the attention bias (if any) is averaged over merged rows/columns.

    Returns:
        (x, size, attn_bias, weights) after merging.
    """
    if size is None:
        size = torch.ones_like(x[..., 0, None])
    if weights is None:
        weights = torch.ones_like(x[..., 0, None])

    x = merge(x * size, mode="sum")
    weights = merge(weights * size, mode="sum")
    size = merge(size, mode="sum")
    x = x / size
    weights = weights / size

    if attn_bias is not None:
        attn_bias = merge_attn_bias(attn_bias, mode="mean")
    return x, size, attn_bias, weights
