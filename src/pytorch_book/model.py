"""Encoder / causal decoder, shared attention, and a fixed-capacity KV cache."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class Config:
    vocab: int
    labels: int = 0
    width: int = 384
    heads: int = 6
    layers: int = 6
    context: int = 256
    naive: bool = False
    checkpointing: bool = False


def attention(q, k, v, mask=None, *, causal=False, naive=False):
    if not naive:
        return F.scaled_dot_product_attention(q, k, v, mask, is_causal=causal)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    if causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    return scores.softmax(dim=-1) @ v


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.naive = cfg.naive
        self.norm1 = nn.LayerNorm(cfg.width)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.proj = nn.Linear(cfg.width, cfg.width)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.width, 4 * cfg.width), nn.GELU(),
            nn.Linear(4 * cfg.width, cfg.width),
        )

    def forward(self, x, mask=None, causal=False, cache=None, positions=None):
        batch, length, width = x.shape
        qkv = self.qkv(self.norm1(x))
        q, k, v = qkv.reshape(batch, length, 3, self.heads, -1).permute(
            2, 0, 3, 1, 4
        ).unbind()
        if cache is not None:
            keys, values = cache
            keys.index_copy_(2, positions, k)
            values.index_copy_(2, positions, v)
            k, v = keys, values
        attended = attention(q, k, v, mask, causal=causal, naive=self.naive)
        x = x + self.proj(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab, cfg.width, padding_idx=0)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.output = nn.Linear(cfg.width, cfg.labels or cfg.vocab)

    def new_cache(self, batch, capacity):
        if not 1 <= capacity <= self.cfg.context or self.cfg.labels or self.cfg.naive:
            raise ValueError("KV cache requires an SDPA decoder and a valid capacity")
        shape = (batch, self.cfg.heads, capacity, self.cfg.width // self.cfg.heads)
        return tuple(
            (self.token.weight.new_zeros(shape), self.token.weight.new_zeros(shape))
            for _ in self.blocks
        )

    def forward(self, ids, cache=None, positions=None):
        if positions is None:
            positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(positions)
        valid = ids.ne(0)
        causal = not self.cfg.labels and cache is None
        mask = valid[:, None, None, :] if self.cfg.labels else None
        if cache is not None:
            slots = torch.arange(cache[0][0].size(2), device=ids.device)
            mask = slots[None, :] <= positions[:, None]
        for i, block in enumerate(self.blocks):
            if self.training and self.cfg.checkpointing:
                x = checkpoint(block, x, mask, causal, use_reentrant=False)
            else:
                x = block(x, mask, causal, None if cache is None else cache[i], positions)
        x = self.norm(x)
        if self.cfg.labels:
            x = (x * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        return self.output(x)
