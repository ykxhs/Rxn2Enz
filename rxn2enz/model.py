"""Reaction-conditioned protein sequence model."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .decoder import PAD, Block, Config, GatedBlock
from .encoder import DualScaleMemory


class Model(nn.Module):
    def __init__(self, c, vocab):
        super().__init__()
        self.config = c
        self.memory_encoder = DualScaleMemory(c, vocab)
        self.embedding = nn.Embedding(23, c.width, padding_idx=PAD)
        self.position = nn.Embedding(c.max_positions, c.width)
        self.blocks = nn.ModuleList(Block(c, i % 2 == 1) for i in range(c.layers))
        self.final_norm = nn.LayerNorm(c.width)
        self.dropout = nn.Dropout(c.dropout)
        self.apply(self._initialize)
        nn.init.normal_(self.memory_encoder.queries, std=0.02)
        nn.init.normal_(self.memory_encoder.null_local, std=0.02)
        for b in self.blocks:
            nn.init.normal_(b.self_attn.out.weight, std=0.02 / math.sqrt(2 * c.layers))
            nn.init.normal_(b.ff[-1].weight, std=0.02 / math.sqrt(2 * c.layers))

        # Initialize gates after the backbone to keep seeded weights reproducible.
        for index, block in enumerate(self.blocks):
            if block.conditional:
                gated = GatedBlock(c)
                mismatch = gated.load_state_dict(block.state_dict(), strict=False)
                assert not mismatch.unexpected_keys and all(k.startswith("gate_net.") for k in mismatch.missing_keys)
                self.blocks[index] = gated

        self.activation_checkpointing = False

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, ids, memory=None, cache=None, incremental=False, projected=None):
        if self.training and self.activation_checkpointing:
            if cache is not None or incremental or projected is not None:
                raise ValueError("Activation checkpointing requires full sequences")
            positions = torch.arange(ids.shape[1], device=ids.device)
            h = self.dropout(self.embedding(ids) + self.position(positions)[None])
            for block in self.blocks:
                h = checkpoint(lambda x, layer=block: layer(x, memory)[0], h, use_reentrant=False)
            return F.linear(self.final_norm(h), self.embedding.weight[:21]), None
        offset = cache[0][0].shape[2] if cache is not None else 0
        positions = torch.arange(offset, offset + ids.shape[1], device=ids.device)
        h = self.dropout(self.embedding(ids) + self.position(positions)[None])
        caches = []
        for i, block in enumerate(self.blocks):
            h, item = block(
                h, memory, None if cache is None else cache[i], incremental, None if projected is None else projected[i]
            )
            caches.append(item)
        # BOS and PAD are input-only.
        logits = F.linear(self.final_norm(h), self.embedding.weight[:21])
        return logits, caches if incremental else None

    def projected_memory(self, memory):
        if memory is None:
            return [None] * len(self.blocks)
        return [
            None if not b.conditional else (b.global_attn.project(memory[0]), b.local_attn.project(memory[1]))
            for b in self.blocks
        ]


def load_checkpoint(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = Model(Config(**state["config"]), state["vocab"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device), state["vocab"]
