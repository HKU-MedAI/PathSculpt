"""
Learnable text prompts for the CONCH text encoder.

``PromptLearner`` follows the context optimisation of CoOp (Zhou et al., "Learning to
Prompt for Vision-Language Models", https://github.com/KaiyangZhou/CoOp, MIT License):
each description is prefixed with ``n_ctx`` learnable context vectors.
``TextEncoder`` runs CONCH's text transformer on those prompt embeddings and returns the
normalised text embedding (taken at the appended CLS token, as in CONCH).
"""

from functools import lru_cache

import torch
from conch.open_clip_custom import get_tokenizer, tokenize
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=1)
def _tokenizer():
    return get_tokenizer()


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.ln_final.weight.dtype
        self.cls_emb = clip_model.cls_emb
        self.register_buffer("attn_mask", self.build_attention_mask(), persistent=False)

    @staticmethod
    def build_attention_mask():
        # causal additive mask: -inf above the diagonal
        mask = torch.empty(128, 128)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        return mask

    @staticmethod
    def _repeat(t, n: int):
        return t.reshape(1, 1, -1).repeat(n, 1, 1)

    @staticmethod
    def build_cls_mask(text, cast_dtype: torch.dtype):
        # the CLS token attends to all non-padding tokens
        cls_mask = (text != 0).unsqueeze(1)
        cls_mask = F.pad(cls_mask, (1, 0, cls_mask.shape[2], 0), value=1.0)
        additive_mask = torch.empty(cls_mask.shape, dtype=cast_dtype, device=cls_mask.device)
        additive_mask.fill_(0)
        additive_mask.masked_fill_(~cls_mask, float("-inf"))
        return torch.repeat_interleave(additive_mask, 12, 0)  # 12 attention heads

    def forward(self, prompts, tokenized_prompts):
        # drop the last position to make room for the CLS token
        prompts = prompts[:, :-1]
        seq_len = prompts.shape[1] + 1
        prompts = torch.cat([prompts, self._repeat(self.cls_emb, prompts.shape[0])], dim=1)
        cls_mask = self.build_cls_mask(tokenized_prompts[:, :-1], self.dtype)
        attn_mask = self.attn_mask[None, :seq_len, :seq_len] + cls_mask[:, :seq_len, :seq_len]

        x = prompts + self.positional_embedding[:seq_len].type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x, attn_mask=attn_mask)
        x = x.permute(1, 0, 2)  # LND -> NLD

        pooled = self.ln_final(x[:, -1])
        return F.normalize(pooled @ self.text_projection, dim=-1)


class PromptLearner(nn.Module):
    """
    Class-specific learnable context for one group of descriptions.

    Each description ``d`` becomes ``[SOS] X_1 ... X_{n_ctx} d [EOS]``, where the X_i are
    learnable vectors (one set per description).
    """

    def __init__(self, descriptions, clip_model, n_ctx):
        super().__init__()
        n_desc = len(descriptions)
        dtype = clip_model.ln_final.weight.dtype
        device = clip_model.ln_final.weight.device
        ctx_dim = clip_model.ln_final.weight.shape[0]
        tokenizer = _tokenizer()

        ctx_vectors = torch.empty(n_desc, n_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)

        descriptions = [d.replace("_", " ") for d in descriptions]
        prompt_prefix = " ".join(["X"] * n_ctx)
        prompts = [prompt_prefix + " " + d for d in descriptions]
        self.tokenized_prompts = torch.cat([tokenize(texts=[p], tokenizer=tokenizer) for p in prompts]).to(device)

        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_prompts).type(dtype)
        # fixed token embeddings around the learnable context
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # description, EOS, padding

        self.n_desc = n_desc
        self.n_ctx = n_ctx

    def forward(self):
        # [n_desc, 1 + n_ctx + rest, dim]
        return torch.cat([self.token_prefix, self.ctx, self.token_suffix], dim=1)
