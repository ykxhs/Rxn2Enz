"""Dual-state directed message passing and dual-scale reaction memory."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .decoder import Attention

NODE_VOCABULARY_KEYS = (
    "atom_number",
    "chirality",
    "degree",
    "formal_charge",
    "num_hydrogens",
    "num_radical_electrons",
    "hybridization",
    "binary",
    "binary",
)


@dataclass
class ReactionEncoderConfig:
    """Architecture configuration; dimensions are not hard-coded in modules."""

    node_hidden_dim: int = 256
    edge_hidden_dim: int = 128
    reaction_dim: int = 256
    num_message_passing_layers: int = 3
    dropout: float = 0.1
    category_embedding_dim: int = 32
    distance_embedding_dim: int = 16
    node_flag_dim: int | None = None


def _vocab_size(feature_vocab: Mapping[str, Any], key: str) -> int:
    values = feature_vocab.get(key)
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError(f"feature vocabulary {key!r} is missing or empty")
    return len(values)


def _tensor(batch: Mapping[str, Any], key: str) -> Tensor:
    value = batch.get(key)
    if not isinstance(value, Tensor):
        raise ValueError(f"batch is missing tensor field {key!r}")
    return value


class AtomStateEncoder(nn.Module):
    """Shared reactant/product atom-state categorical encoder."""

    def __init__(self, config: ReactionEncoderConfig, feature_vocab: Mapping[str, Any], node_flag_dim: int) -> None:
        super().__init__()
        self.node_flag_dim = node_flag_dim
        self.embeddings = nn.ModuleList(
            [nn.Embedding(_vocab_size(feature_vocab, key), config.category_embedding_dim) for key in NODE_VOCABULARY_KEYS]
        )
        state_input_dim = len(NODE_VOCABULARY_KEYS) * config.category_embedding_dim
        self.state_mlp = nn.Sequential(
            nn.Linear(state_input_dim, config.node_hidden_dim),
            nn.LayerNorm(config.node_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.distance_embedding = nn.Embedding(_vocab_size(feature_vocab, "distance_labels"), config.distance_embedding_dim)
        fusion_input_dim = 2 * config.node_hidden_dim + 2 + node_flag_dim + config.distance_embedding_dim
        self.node_mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, config.node_hidden_dim),
            nn.LayerNorm(config.node_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

    def encode_state(self, categories: Tensor) -> Tensor:
        if categories.ndim != 2 or categories.shape[1] != len(self.embeddings):
            raise ValueError("node categorical features must have shape [N, 9]")
        vectors = [embedding(categories[:, column].long()) for column, embedding in enumerate(self.embeddings)]
        return self.state_mlp(torch.cat(vectors, dim=-1))

    def forward(
        self,
        node_cat_reactant: Tensor,
        node_cat_product: Tensor,
        node_present: Tensor,
        node_flags: Tensor,
        node_distance: Tensor,
    ) -> Tensor:
        if node_present.shape != (node_cat_reactant.shape[0], 2):
            raise ValueError("node_present must have shape [N, 2]")
        if node_flags.ndim != 2 or node_flags.shape[1] != self.node_flag_dim:
            raise ValueError(f"node_flags must have shape [N, {self.node_flag_dim}]")
        z_reactant = self.encode_state(node_cat_reactant)
        z_product = self.encode_state(node_cat_product)
        features = torch.cat(
            (
                z_reactant,
                z_product,
                node_present.float(),
                node_flags.float(),
                self.distance_embedding(node_distance.long()),
            ),
            dim=-1,
        )
        return self.node_mlp(features)


class BondStateEncoder(nn.Module):
    """Shared reactant/product bond-state categorical encoder."""

    def __init__(self, config: ReactionEncoderConfig, feature_vocab: Mapping[str, Any]) -> None:
        super().__init__()
        embedding_dim = config.category_embedding_dim
        self.bond_type_embedding = nn.Embedding(_vocab_size(feature_vocab, "bond_type"), embedding_dim)
        self.bond_stereo_embedding = nn.Embedding(_vocab_size(feature_vocab, "bond_stereo"), embedding_dim)
        # Preprocessing stores bond flags as raw uint8 0/1, unlike node
        # aromatic/ring categories which use the four-entry binary vocabulary.
        self.conjugation_embedding = nn.Embedding(2, embedding_dim)
        self.ring_embedding = nn.Embedding(2, embedding_dim)
        self.change_embedding = nn.Embedding(_vocab_size(feature_vocab, "edge_change"), embedding_dim)
        state_input_dim = 4 * embedding_dim
        self.state_mlp = nn.Sequential(
            nn.Linear(state_input_dim, config.edge_hidden_dim),
            nn.LayerNorm(config.edge_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * config.edge_hidden_dim + embedding_dim, config.edge_hidden_dim),
            nn.LayerNorm(config.edge_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

    def encode_state(self, categories: Tensor, flags: Tensor) -> Tensor:
        if categories.ndim != 2 or categories.shape[1] != 2 or flags.shape != categories.shape:
            raise ValueError("edge categories and state flags must each have shape [E, 2]")
        vectors = (
            self.bond_type_embedding(categories[:, 0].long()),
            self.bond_stereo_embedding(categories[:, 1].long()),
            self.conjugation_embedding(flags[:, 0].long()),
            self.ring_embedding(flags[:, 1].long()),
        )
        return self.state_mlp(torch.cat(vectors, dim=-1))

    def forward(
        self,
        edge_cat_reactant: Tensor,
        edge_cat_product: Tensor,
        edge_change: Tensor,
        edge_flags_reactant: Tensor,
        edge_flags_product: Tensor,
    ) -> Tensor:
        r_state = self.encode_state(edge_cat_reactant, edge_flags_reactant)
        p_state = self.encode_state(edge_cat_product, edge_flags_product)
        if edge_change.ndim != 1 or edge_change.shape[0] != r_state.shape[0]:
            raise ValueError("edge_change must have shape [E]")
        return self.edge_mlp(torch.cat((r_state, p_state, self.change_embedding(edge_change.long())), dim=-1))


class DualStateDMPNN(nn.Module):
    """Directed message passing over the union of reactant/product bonds."""

    def __init__(self, config: ReactionEncoderConfig) -> None:
        super().__init__()
        self.message_dim = config.node_hidden_dim
        self.initial_message = nn.Sequential(
            nn.Linear(config.node_hidden_dim + config.edge_hidden_dim, self.message_dim),
            nn.LayerNorm(self.message_dim),
            nn.GELU(),
        )
        update_input_dim = config.node_hidden_dim + config.edge_hidden_dim + self.message_dim
        self.update_inputs = nn.ModuleList(
            [nn.Linear(update_input_dim, self.message_dim) for _ in range(config.num_message_passing_layers)]
        )
        self.grus = nn.ModuleList([nn.GRUCell(self.message_dim, self.message_dim) for _ in self.update_inputs])
        self.norms = nn.ModuleList([nn.LayerNorm(self.message_dim) for _ in self.update_inputs])
        self.dropout = nn.Dropout(config.dropout)
        self.readout = nn.Sequential(
            nn.Linear(config.node_hidden_dim + self.message_dim, config.node_hidden_dim),
            nn.LayerNorm(config.node_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

    @staticmethod
    def _reverse_edge_index(edge_index: Tensor, num_nodes: int) -> Tensor:
        """Find each directed edge's reverse without relying on input ordering."""
        if edge_index.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=edge_index.device)
        source, target = edge_index[0].long(), edge_index[1].long()
        keys = source * num_nodes + target
        sorted_keys, order = torch.sort(keys)
        reverse_keys = target * num_nodes + source
        locations = torch.searchsorted(sorted_keys, reverse_keys)
        if torch.any(locations >= sorted_keys.numel()):
            raise ValueError("every directed edge must have a reverse edge")
        reverse_index = order[locations]
        if not torch.equal(keys[reverse_index], reverse_keys):
            raise ValueError("every directed edge must have exactly one reverse edge")
        return reverse_index

    def forward(self, node_state: Tensor, edge_state: Tensor, edge_index: Tensor) -> Tensor:
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")
        if edge_state.shape[0] != edge_index.shape[1]:
            raise ValueError("edge_state and edge_index must contain the same number of edges")
        num_nodes, num_edges = node_state.shape[0], edge_index.shape[1]
        source, target = edge_index[0].long(), edge_index[1].long()
        if num_edges and (torch.any(source < 0) or torch.any(target < 0) or torch.any(source >= num_nodes) or torch.any(target >= num_nodes)):
            raise ValueError("edge_index contains a node outside the batch")
        messages = self.initial_message(torch.cat((node_state[source], edge_state), dim=-1))
        reverse = self._reverse_edge_index(edge_index, num_nodes)
        for input_layer, gru, norm in zip(self.update_inputs, self.grus, self.norms):
            incoming = messages.new_zeros((num_nodes, self.message_dim))
            incoming.index_add_(0, target, messages)
            # For i -> j, aggregate k -> i, explicitly excluding j -> i.
            aggregate = incoming[source] - messages[reverse]
            update_input = input_layer(torch.cat((node_state[source], edge_state, aggregate), dim=-1))
            updated = gru(update_input, messages)
            # Dimensions match, so a residual can be applied safely.
            messages = messages + self.dropout(F.gelu(norm(updated)))
        incoming = messages.new_zeros((num_nodes, self.message_dim))
        incoming.index_add_(0, target, messages)
        return self.readout(torch.cat((node_state, incoming), dim=-1))




def collate_reaction_graphs(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Batch numerical graph tensors without using atom-map identifiers."""
    if not samples:
        raise ValueError("cannot collate an empty graph batch")
    node_keys = ("node_cat_reactant", "node_cat_product", "node_present", "node_flags", "node_distance")
    edge_keys = ("edge_cat_reactant", "edge_cat_product", "edge_flags", "edge_change",
                 "edge_flags_reactant", "edge_flags_product")
    output: dict[str, Tensor] = {}
    for key in node_keys:
        output[key] = torch.cat([_tensor(sample, key) for sample in samples], dim=0)
    for key in edge_keys:
        output[key] = torch.cat([_tensor(sample, key) for sample in samples], dim=0)
    edge_indices: list[Tensor] = []
    batch_indices: list[Tensor] = []
    offset = 0
    for graph_index, sample in enumerate(samples):
        num_nodes = int(sample["num_nodes"])
        edge_indices.append(_tensor(sample, "edge_index") + offset)
        batch_indices.append(torch.full((num_nodes,), graph_index, dtype=torch.long))
        offset += num_nodes
    output["edge_index"] = torch.cat(edge_indices, dim=1)
    output["batch"] = torch.cat(batch_indices, dim=0)
    return output

class DualScaleMemory(nn.Module):
    def __init__(self, c, vocab):
        super().__init__()
        gc = ReactionEncoderConfig(node_hidden_dim=c.graph_width, edge_hidden_dim=192,
            reaction_dim=c.width, num_message_passing_layers=c.graph_layers, dropout=c.dropout)
        self.atom = AtomStateEncoder(gc, vocab, len(vocab['node_flag_columns']))
        self.bond = BondStateEncoder(gc, vocab)
        self.message = DualStateDMPNN(gc)
        self.project = nn.Sequential(nn.Linear(c.graph_width, c.width), nn.LayerNorm(c.width))
        self.queries = nn.Parameter(torch.empty(c.slots, c.width))
        self.null_local = nn.Parameter(torch.empty(1, c.width))
        self.pool = Attention(c, True)
        self.global_norm = nn.LayerNorm(c.width)

    def forward(self, b):
        atom = self.atom(b['node_cat_reactant'], b['node_cat_product'], b['node_present'],
                         b['node_flags'], b['node_distance'])
        bond = self.bond(b['edge_cat_reactant'], b['edge_cat_product'], b['edge_change'],
                         b['edge_flags_reactant'], b['edge_flags_product'])
        nodes = self.project(self.message(atom, bond, b['edge_index']))
        # Indices and padding masks are made on CPU once per batch; no per-graph GPU loop.
        padded = torch.cat((nodes, nodes.new_zeros(1, nodes.shape[-1])), 0)[b['padded_indices']]
        query = self.queries[None].expand(padded.shape[0], -1, -1)
        glob, _ = self.pool(query, padded, b['node_valid'][:, None, None, :])
        glob = self.global_norm(glob + query)
        local = torch.cat((padded, self.null_local[None].expand(padded.shape[0], -1, -1)), 1)
        count = glob.shape[0] // 2
        # First half: independent unmapped molecular graphs. Second half: mapped local graphs.
        local = local[count:] * b['local_available'][:, None, None].to(local.dtype)
        return glob[:count], local, b['local_valid'][count:]
