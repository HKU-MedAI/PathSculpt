"""
Knowledge-guided Token Merging (KTM) for the official TITAN and PRISM slide encoders.

KTM is attached at run time to a slide encoder loaded from Hugging Face
(``MahmoodLab/TITAN`` or ``paige-ai/Prism``). No upstream source code or weights are
redistributed: the module forwards of the loaded model are wrapped, and the keys used
for matching are read from the encoder's own projection layers with forward hooks.

TITAN: after the self-attention of every Transformer block, ``int((N - 1) * ratio)``
patch tokens (the class token is never merged) are merged by importance-weighted
bipartite soft matching; the ALiBi attention bias and the importance scores are merged
alongside the tokens.

PRISM: after the cross-attention of every Perceiver layer except the last,
``int(N * ratio)`` context tokens are merged in the same way, and the context mask is
merged with ``max``.

Usage::

    enable_ktm(model, "titan", ratio=0.2)
    token_weights = titan_token_weights(features, coords, patch_size_lv0, weights)
    with ktm_importance(model, token_weights):
        embedding = model.encode_slide_from_patch_features(features, coords, patch_size_lv0)
"""

from contextlib import contextmanager
from types import MethodType

import torch
import torch.nn.functional as F

from models.merge import bipartite_soft_matching, merge_wavg


class _KTMState:
    def __init__(self, ratio):
        self.ratio = float(ratio)
        self.weights = None  # [1, N, 1], aligned with the encoder's token order


def _capture_output(module, attr):
    def hook(_module, _inputs, output):
        setattr(module, attr, output)

    return hook


# --------------------------------------------------------------------------- TITAN


def _titan_block_ktm(block, x, attn_bias, bg_mask, size, weights, ratio):
    attn = block.attn
    x_attn = attn(block.norm1(x), attn_bias=attn_bias, bg_mask=bg_mask)

    qkv = block.attn._ktm_qkv
    block.attn._ktm_qkv = None
    bsz, n_tok, _ = qkv.shape
    k = qkv.reshape(bsz, n_tok, 3, attn.num_heads, attn.head_dim)[:, :, 1].permute(0, 2, 1, 3)
    metric = attn.k_norm(k).mean(dim=1)  # [B, N, head_dim], keys averaged over heads

    x = x + block.drop_path1(block.ls1(x_attn))

    merge, merge_attn_bias = bipartite_soft_matching(
        metric[:, 1:], r=int((x.shape[1] - 1) * ratio), weights=weights
    )
    bias_patches = attn_bias[:, :, 1:, 1:] if attn_bias is not None else None
    x_patches, size, bias_patches, weights = merge_wavg(
        merge, merge_attn_bias, x[:, 1:], bias_patches, size, weights
    )
    x = torch.cat([x[:, :1], x_patches], dim=1)
    if bias_patches is not None:
        attn_bias = F.pad(bias_patches, (1, 0, 1, 0))

    x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
    return x, attn_bias, size, weights


def _titan_blocks_forward(self, x, attn_mask, bg_mask=None):
    state = self._ktm
    size, weights = None, state.weights
    if weights is not None and weights.shape[1] != x.shape[1] - 1:
        raise ValueError(
            f"KTM: {weights.shape[1]} importance scores for {x.shape[1] - 1} TITAN patch tokens. "
            "Align the scores with models.ktm.titan_token_weights."
        )
    for block in self.modules_list:
        x, attn_mask, size, weights = _titan_block_ktm(block, x, attn_mask, bg_mask, size, weights, state.ratio)
    return x


def titan_token_weights(features, coords, patch_size_lv0, weights):
    """
    Align per-patch importance scores with TITAN's patch tokens.

    TITAN (``preprocess_features``) places the patch features on a grid built from the
    coordinates, sums patches that fall into the same cell, and drops cells whose summed
    feature is all zero; the remaining cells become tokens in row-major order. The scores
    are mapped the same way, averaging the scores of patches that share a cell. Without
    shared cells or all-zero patches this is a reordering of ``weights``.
    """
    features = features.squeeze(0) if features.dim() == 3 else features
    coords = coords.squeeze(0) if coords.dim() == 3 else coords
    grid = torch.floor_divide(coords - coords.min(dim=0).values, int(patch_size_lv0))
    grid = grid - grid.min(dim=0).values
    height, width = (int(v) + 1 for v in grid.max(dim=0).values.tolist())
    cell = grid[:, 0] * width + grid[:, 1]

    n_cells = height * width
    feature_grid = torch.zeros(n_cells, features.shape[-1], device=features.device, dtype=features.dtype)
    feature_grid.index_add_(0, cell, features.detach())
    foreground = torch.any(feature_grid != 0, dim=-1)

    weights = weights.detach()
    w_sum = torch.zeros(n_cells, device=weights.device, dtype=weights.dtype).index_add_(0, cell, weights)
    count = torch.zeros(n_cells, device=weights.device, dtype=weights.dtype).index_add_(
        0, cell, torch.ones_like(weights)
    )
    return (w_sum / count.clamp(min=1))[foreground]


def _enable_titan(model, ratio):
    blocks = model.vision_encoder.blocks
    for block in blocks.modules_list:
        block.attn.qkv.register_forward_hook(_capture_output(block.attn, "_ktm_qkv"))
    blocks._ktm = _KTMState(ratio)
    blocks.forward = MethodType(_titan_blocks_forward, blocks)
    return blocks._ktm


# --------------------------------------------------------------------------- PRISM


def _prism_perceiver_forward(self, context, attn_mask):
    state = self._ktm
    bsz, n_ctx, _ = context.shape
    attn_mask = attn_mask.reshape(bsz, 1, n_ctx).expand(-1, self.latent_seq, -1)
    x = self.latents.unsqueeze(0).expand(bsz, -1, -1)
    size, weights = None, state.weights
    if weights is not None and weights.shape[1] != n_ctx:
        raise ValueError(f"KTM: {weights.shape[1]} importance scores for {n_ctx} PRISM context tokens.")

    n_layers = len(self.layers)
    for i, layer in enumerate(self.layers):
        xattn = layer["xattn"]
        # K/V are recomputed from the (merged) context in every layer instead of being
        # reused from the shared-weight cache, because the context changes after merging.
        xattn_out, _, _ = xattn["xattn"](x, c=context, kvt=None, attn_mask=attn_mask)
        x = xattn_out + x
        x = xattn["ff"](x) + x

        if i < n_layers - 1:
            cross = xattn["xattn"]
            kv = cross._ktm_kv
            cross._ktm_kv = None
            metric = kv.reshape(bsz, context.shape[1], 2, cross.heads, cross.head_dim)[:, :, 0].mean(dim=2)
            merge, merge_attn_bias = bipartite_soft_matching(
                metric, r=int(context.shape[1] * state.ratio), weights=weights
            )
            context, size, _, weights = merge_wavg(merge, merge_attn_bias, context, None, size, weights)
            mask = merge(attn_mask[:, 0, :].unsqueeze(-1).float(), mode="max").squeeze(-1).bool()
            attn_mask = mask.reshape(bsz, 1, -1).expand(-1, self.latent_seq, -1)

        for mhsa in layer["tf"]:
            x = mhsa["mhsa"](x) + x
            x = mhsa["ff"](x) + x
    return x


def _enable_prism(model, ratio):
    perceiver = model.image_resampler.perceiver
    seen = set()
    for layer in perceiver.layers:
        cross = layer["xattn"]["xattn"]
        if id(cross) not in seen:  # later layers share their cross-attention module
            cross.to_kv.register_forward_hook(_capture_output(cross, "_ktm_kv"))
            seen.add(id(cross))
    perceiver._ktm = _KTMState(ratio)
    perceiver.forward = MethodType(_prism_perceiver_forward, perceiver)
    return perceiver._ktm


# --------------------------------------------------------------------------- API


def enable_ktm(model, backbone, ratio):
    """Attach KTM to a loaded TITAN (``backbone="titan"``) or PRISM (``"prism"``) model."""
    if getattr(model, "_ktm_state", None) is not None:
        model._ktm_state.ratio = float(ratio)
        return model
    if backbone == "titan":
        model._ktm_state = _enable_titan(model, ratio)
    elif backbone == "prism":
        model._ktm_state = _enable_prism(model, ratio)
    else:
        raise ValueError(f"Unknown backbone for KTM: {backbone}")
    return model


@contextmanager
def ktm_importance(model, weights):
    """
    Provide the importance scores of the tokens about to be encoded.

    ``weights`` is a [N] tensor aligned with the encoder's token order (for TITAN,
    map the per-patch scores with :func:`titan_token_weights` first). It is used only for
    matching and is detached from the graph.
    """
    state = getattr(model, "_ktm_state", None)
    if state is None:
        yield
        return
    state.weights = weights.detach().reshape(1, -1, 1)
    try:
        yield
    finally:
        state.weights = None
