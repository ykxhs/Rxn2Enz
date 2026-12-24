"""Rxn2Enz model, with paper checkpoint parameter names."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .decoder import Config, Block, GatedBlock, PAD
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
        nn.init.normal_(self.memory_encoder.queries, std=.02)
        nn.init.normal_(self.memory_encoder.null_local, std=.02)
        for b in self.blocks:
            nn.init.normal_(b.self_attn.out.weight, std=.02 / math.sqrt(2 * c.layers))
            nn.init.normal_(b.ff[-1].weight, std=.02 / math.sqrt(2 * c.layers))

        # Preserve the paper's seeded initialization order before installing dynamic gates.
        for index, block in enumerate(self.blocks):
            if block.conditional:
                gated = GatedBlock(c)
                common = {k: v for k, v in block.state_dict().items() if k != 'gates'}
                mismatch = gated.load_state_dict(common, strict=False)
                assert not mismatch.unexpected_keys and all(k.startswith('gate_net.') for k in mismatch.missing_keys)
                self.blocks[index] = gated

        self.activation_checkpointing = False

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=.02)
            if isinstance(module, nn.Linear) and module.bias is not None: nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight); nn.init.zeros_(module.bias)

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
            h, item = block(h, memory, None if cache is None else cache[i], incremental,
                            None if projected is None else projected[i])
            caches.append(item)
        # BOS/PAD are input-only. Every output is an amino acid or EOS.
        logits = F.linear(self.final_norm(h), self.embedding.weight[:21])
        return logits, caches if incremental else None

    def projected_memory(self, memory):
        if memory is None:
            return [None] * len(self.blocks)
        return [None if not b.conditional else
                (b.global_attn.project(memory[0]) if b.global_attn is not None else None,
                 b.local_attn.project(memory[1]) if b.local_attn is not None else None) for b in self.blocks]

    def set_variant(self, variant):
        """Apply one paper ablation to a full initialized or pretrained model."""
        if variant == "full":
            return self
        if variant not in {"global_only", "local_only", "fixed_gate"}:
            raise ValueError(f"Unknown model variant: {variant}")
        if variant != "fixed_gate":
            self.memory_encoder = SingleMemory(self.memory_encoder, variant == "global_only")
        for index, block in enumerate(self.blocks):
            if block.conditional:
                self.blocks[index] = (FixedGateFusion(block) if variant == "fixed_gate" else
                                      SingleBranchFusion(block, variant, self.config))
        return self


class SingleMemory(nn.Module):
    """Keep the shared atom encoder; only the selected, disconnected graph view is read out."""
    def __init__(self, source, global_view):
        super().__init__()
        self.global_view = global_view
        for name in ('atom', 'bond', 'message', 'project'):
            setattr(self, name, getattr(source, name))
        if global_view:
            self.queries, self.pool, self.global_norm = source.queries, source.pool, source.global_norm
        else:
            self.null_local = source.null_local

    def forward(self, b):
        atom = self.atom(b['node_cat_reactant'], b['node_cat_product'], b['node_present'],
                         b['node_flags'], b['node_distance'])
        bond = self.bond(b['edge_cat_reactant'], b['edge_cat_product'], b['edge_change'],
                         b['edge_flags_reactant'], b['edge_flags_product'])
        nodes = self.project(self.message(atom, bond, b['edge_index']))
        count = b['local_available'].shape[0]
        assert b['padded_indices'].shape[0] == count * 2
        view = slice(0, count) if self.global_view else slice(count, None)
        padded = torch.cat((nodes, nodes.new_zeros(1, nodes.shape[-1])), 0)[b['padded_indices'][view]]
        if self.global_view:
            query = self.queries[None].expand(count, -1, -1)
            slots, _ = self.pool(query, padded, b['node_valid'][view, None, None, :])
            return self.global_norm(slots + query), None, None
        local = torch.cat((padded, self.null_local[None].expand(count, -1, -1)), 1)
        local = local * b['local_available'][:, None, None].to(local.dtype)
        return None, local, b['local_valid'][view]

def keep_gate(source, width, heads, branch):
    # Select the original h and retained context columns and ONLY the retained logits.
    # No random reinitialization of surviving gate weights, including the logit(0.1) bias.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        a, gelu, b = source
        new_a = nn.Linear(2 * width, a.out_features)
        pos = (1 + branch) * width
        new_a.weight.copy_(torch.cat((a.weight[:, :width], a.weight[:, pos:pos+width]), 1))
        new_a.bias.copy_(a.bias)
        new_b = nn.Linear(b.in_features, heads)
        subset = slice(branch * heads, (branch + 1) * heads)
        new_b.weight.copy_(b.weight[subset])
        new_b.bias.copy_(b.bias[subset])
    return nn.Sequential(new_a, gelu, new_b)

class SingleBranchFusion(nn.Module):
    conditional = True

    def __init__(self, source, variant, config):
        super().__init__()
        for name in ('self_norm', 'self_attn', 'drop', 'condition_norm', 'ff_norm', 'ff'):
            setattr(self, name, getattr(source, name))
        self.global_attn = None if variant == 'local_only' else source.global_attn
        self.local_attn = None if variant == 'global_only' else source.local_attn
        self.gate_net = keep_gate(source.gate_net, config.width, config.heads, int(variant == 'local_only'))

    def forward(self, h, memory=None, cache=None, incremental=False, projected=None):
        value, cache_out = self.self_attn(self.self_norm(h), cache=cache, incremental=incremental)
        h = h + self.drop(value)
        if memory is not None:
            g, local, valid = memory
            pg, pl = (None, None) if projected is None else projected
            q = self.condition_norm(h)
            if self.global_attn is not None:
                ug, _ = self.global_attn(q, g, projected=pg)
            if self.local_attn is not None:
                ul, _ = self.local_attn(q, local, valid[:, None, None, :], projected=pl)
            attn, v = (self.global_attn, ug) if self.local_attn is None else (self.local_attn, ul)
            features = torch.cat([F.layer_norm(x, (h.shape[-1],)) for x in (h, v)], -1)
            hidden = self.gate_net[1](self.gate_net[0](features))
            with torch.autocast(device_type=h.device.type, enabled=False):
                gate = self.gate_net[2](hidden.float()).sigmoid()
            values = v.view(*v.shape[:2], attn.heads, attn.dim)
            update = attn.out((values * gate[..., None].to(values.dtype)).reshape_as(v))
            h = h + self.drop(update)
        return h + self.drop(self.ff(self.ff_norm(h))), cache_out

class FixedGateFusion(nn.Module):
    conditional = True

    def __init__(self, source):
        super().__init__()
        for name in ('self_norm', 'self_attn', 'drop', 'condition_norm', 'ff_norm', 'ff',
                     'global_attn', 'local_attn'):
            setattr(self, name, getattr(source, name))
        # Nonpersistent, since the constant is part of the hashed experiment protocol.
        self.register_buffer('scale', torch.full((1, 1, 1), 0.1), persistent=False)

    def forward(self, h, memory=None, cache=None, incremental=False, projected=None):
        value, cache_out = self.self_attn(self.self_norm(h), cache=cache, incremental=incremental)
        h = h + self.drop(value)
        if memory is not None:
            g, local, valid = memory
            pg, pl = (None, None) if projected is None else projected
            q = self.condition_norm(h)
            ug, _ = self.global_attn(q, g, projected=pg)
            ul, _ = self.local_attn(q, local, valid[:, None, None, :], projected=pl)
            # Match GatedBlock: cast each multiplier to the head dtype before projection.
            gv = self.global_attn.out(ug * self.scale.to(ug.dtype))
            lv = self.local_attn.out(ul * self.scale.to(ul.dtype))
            h = h + self.drop(gv + lv)
        return h + self.drop(self.ff(self.ff_norm(h))), cache_out

def load_checkpoint(path, device="cpu", variant=None):
    """Load the original or public checkpoint with strict state-key checks."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = Model(Config(**state["config"]), state["vocab"])
    model.set_variant(variant or state.get("variant", "full"))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device), state["vocab"]
