"""Autoregressive protein decoder and residue/head-wise conditioning."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

AA = "ACDEFGHIKLMNPQRSTVWY"
EOS, BOS, PAD = 20, 21, 22
ENCODE = {c: i for i, c in enumerate(AA)}

@dataclass
class Config:
    width: int = 512
    heads: int = 8
    layers: int = 32
    ffn: int = 1024
    graph_width: int = 384
    graph_layers: int = 6
    slots: int = 32
    dropout: float = .1
    max_positions: int = 1024

    def __post_init__(self):
        if self.heads < 1 or self.width < 1 or self.width % self.heads:
            raise ValueError("Decoder width must be divisible by the number of heads")
        if min(self.layers, self.ffn, self.graph_width, self.graph_layers, self.slots) < 1 or self.layers < 2:
            raise ValueError("Invalid decoder or graph encoder dimensions")
        if self.max_positions < 8 or self.max_positions % 8 or not 0 <= self.dropout < 1:
            raise ValueError("max_positions must be a positive multiple of eight and dropout must be in [0, 1)")

class Attention(nn.Module):
    def __init__(self, c, cross=False):
        super().__init__()
        self.heads, self.dim, self.dropout = c.heads, c.width // c.heads, c.dropout
        self.q = nn.Linear(c.width, c.width, bias=False)
        self.kv = nn.Linear(c.width, c.width * 2, bias=False)
        self.out = nn.Linear(c.width, c.width, bias=False)

    def split(self, x):
        return x.view(x.shape[0], x.shape[1], self.heads, self.dim).transpose(1, 2)

    def project(self, x):
        return tuple(self.split(t) for t in self.kv(x).chunk(2, -1))

    def forward(self, x, memory=None, mask=None, cache=None, incremental=False, projected=None):
        q = self.split(self.q(x))
        k, v = projected if projected is not None else self.project(x if memory is None else memory)
        if cache is not None:
            k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
        # Full-prefix training is causal. A cached single-token query may read all past keys.
        causal = memory is None and projected is None and not incremental
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
            is_causal=causal, dropout_p=self.dropout if self.training else 0.)
        y = self.out(y.transpose(1, 2).contiguous().view_as(x))
        return y, (k, v) if incremental else None

class Block(nn.Module):
    def __init__(self, c, conditional):
        super().__init__()
        self.self_norm = nn.LayerNorm(c.width)
        self.self_attn = Attention(c)
        self.ff_norm = nn.LayerNorm(c.width)
        self.ff = nn.Sequential(nn.Linear(c.width, c.ffn), nn.GELU(approximate='tanh'),
                                nn.Linear(c.ffn, c.width))
        self.drop = nn.Dropout(c.dropout)
        self.conditional = conditional
        if conditional:
            self.condition_norm = nn.LayerNorm(c.width)
            self.global_attn, self.local_attn = Attention(c, True), Attention(c, True)
            self.gates = nn.Parameter(torch.full((2,), .1))

    def forward(self, h, memory=None, cache=None, incremental=False, projected=None):
        value, new_cache = self.self_attn(self.self_norm(h), cache=cache, incremental=incremental)
        h = h + self.drop(value)
        return h + self.drop(self.ff(self.ff_norm(h))), new_cache

class HeadAttention(Attention):
    def forward(self, x, memory=None, mask=None, cache=None, incremental=False, projected=None):
        assert memory is not None and cache is None and not incremental
        q = self.split(self.q(x))
        k, v = projected if projected is not None else self.project(memory)
        heads = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.)
        # Output projection is deferred until after the dynamic per-head gate.
        return heads.transpose(1, 2).contiguous().view_as(x), None

class GatedBlock(Block):
    def __init__(self, c):
        super().__init__(c, True)
        del self.gates
        self.global_attn, self.local_attn = HeadAttention(c, True), HeadAttention(c, True)
        self.gate_net = nn.Sequential(nn.Linear(3*c.width, 64), nn.GELU(approximate='tanh'),
                                      nn.Linear(64, 2*c.heads))
        nn.init.normal_(self.gate_net[0].weight, std=.02)
        nn.init.zeros_(self.gate_net[0].bias)
        nn.init.zeros_(self.gate_net[2].weight)
        nn.init.constant_(self.gate_net[2].bias, math.log(.1/.9))

    def forward(self, h, memory=None, cache=None, incremental=False, projected=None):
        value, new_cache = self.self_attn(self.self_norm(h), cache=cache, incremental=incremental)
        h = h + self.drop(value)
        if memory is not None:
            glob, local, valid = memory
            query = self.condition_norm(h)
            pg, pl = projected if projected is not None else (None, None)
            ug, _ = self.global_attn(query, glob, projected=pg)
            ul, _ = self.local_attn(query, local, valid[:, None, None, :], projected=pl)
            width = h.shape[-1]
            features = torch.cat([F.layer_norm(x, (width,)) for x in (h, ug, ul)], -1)
            hidden = self.gate_net[1](self.gate_net[0](features))
            # Keep the logit(0.1) bias in FP32 so autocast does not shift the initial gate.
            with torch.autocast(device_type=h.device.type, enabled=False):
                gates = self.gate_net[2](hidden.float()).sigmoid().view(*h.shape[:2], 2, self.global_attn.heads)
            def project(attn, values, gate):
                shaped = values.view(*values.shape[:2], attn.heads, attn.dim)
                return attn.out((shaped * gate[..., None].to(shaped.dtype)).reshape_as(values))
            gv = project(self.global_attn, ug, gates[:, :, 0])
            lv = project(self.local_attn, ul, gates[:, :, 1])
            h = h + self.drop(gv + lv)
        return h + self.drop(self.ff(self.ff_norm(h))), new_cache

def sequence_batch(sequences, device='cpu'):
    n = max(map(len, sequences)) + 1
    # Round padding only, never truncate or introduce EOS at artificial boundaries.
    n = (n + 7) // 8 * 8
    x = torch.full((len(sequences), n), PAD, dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, seq in enumerate(sequences):
        values = [ENCODE[c] for c in seq]
        x[i, :len(seq)+1] = torch.tensor([BOS] + values)
        y[i, :len(seq)+1] = torch.tensor(values + [EOS])
    return x.to(device), y.to(device)
