"""Fixed categorical reaction graphs and mapped local reaction centers."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict, deque
from functools import lru_cache
from typing import Any, Iterable

import torch
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

ATOM_FEATURE_COLUMNS = (
    "atomic_number",
    "chirality",
    "degree",
    "formal_charge",
    "num_hydrogens",
    "num_radical_electrons",
    "hybridization",
    "is_aromatic",
    "is_in_ring",
)
NODE_FLAG_COLUMNS = (
    "is_changed_atom",
    "is_broken_bond_endpoint",
    "is_formed_bond_endpoint",
    "is_order_changed_bond_endpoint",
    "distance_reachable",
    "is_reaction_center",
)
EDGE_FLAG_COLUMNS = ("is_conjugated", "is_in_ring")

ABSENT_ID = 0
UNK_ID = 1
DISTANCE_UNREACHABLE = 9


def _enum_name(value: Any) -> str:
    return getattr(value, "name", str(value).split(".")[-1])


class FixedVocab:
    """Small immutable categorical vocabulary with reserved absent/unknown IDs."""

    def __init__(self, names: Iterable[str], *, absent: bool = True) -> None:
        labels = list(names)
        if len(labels) != len(set(labels)):
            raise ValueError("vocabulary labels must be unique")
        self.labels = (("ABSENT", "UNK") if absent else ("UNK",)) + tuple(labels)
        self._to_id = {label: idx for idx, label in enumerate(self.labels)}

    def get(self, label: str) -> int:
        return self._to_id.get(label, self._to_id["UNK"])


ATOM_NUMBER_VOCAB = FixedVocab([str(i) for i in range(1, 119)])
CHIRALITY_VOCAB = FixedVocab(("NONE", "CW", "CCW", "OTHER"))
DEGREE_VOCAB = FixedVocab(tuple(str(i) for i in range(7)) + ("OTHER",))
CHARGE_VOCAB = FixedVocab(tuple(str(i) for i in range(-5, 6)) + ("OTHER",))
HYDROGEN_VOCAB = FixedVocab(tuple(str(i) for i in range(5)) + ("OTHER",))
RADICAL_VOCAB = FixedVocab(tuple(str(i) for i in range(5)) + ("OTHER",))
HYBRIDIZATION_VOCAB = FixedVocab(("UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER"))
BINARY_VOCAB = FixedVocab(("FALSE", "TRUE"))

# NO_BOND marks a union edge missing on one side of the reaction.
BOND_TYPE_VOCAB = FixedVocab(("NO_BOND", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "OTHER"), absent=False)
BOND_STEREO_VOCAB = FixedVocab(("NONE", "ANY", "Z", "E", "CIS", "TRANS", "OTHER"), absent=False)
EDGE_CHANGE_VOCAB = FixedVocab(("UNCHANGED", "FORMED", "BROKEN", "ORDER_CHANGED"), absent=False)


def vocabulary_metadata() -> dict[str, Any]:
    return {
        "node_cat_columns": list(ATOM_FEATURE_COLUMNS),
        "node_flag_columns": list(NODE_FLAG_COLUMNS),
        "edge_flag_columns": list(EDGE_FLAG_COLUMNS),
        "distance_labels": ["0", "1", "2", "3", "4", "5", "6", "7", ">=8", "UNREACHABLE"],
        "atom_number": list(ATOM_NUMBER_VOCAB.labels),
        "chirality": list(CHIRALITY_VOCAB.labels),
        "degree": list(DEGREE_VOCAB.labels),
        "formal_charge": list(CHARGE_VOCAB.labels),
        "num_hydrogens": list(HYDROGEN_VOCAB.labels),
        "num_radical_electrons": list(RADICAL_VOCAB.labels),
        "hybridization": list(HYBRIDIZATION_VOCAB.labels),
        "binary": list(BINARY_VOCAB.labels),
        "bond_type": list(BOND_TYPE_VOCAB.labels),
        "bond_stereo": list(BOND_STEREO_VOCAB.labels),
        "edge_change": list(EDGE_CHANGE_VOCAB.labels),
        "model_input_fields": [
            "node_cat_reactant",
            "node_cat_product",
            "node_present",
            "node_flags",
            "node_distance",
            "edge_index",
            "edge_cat_reactant",
            "edge_cat_product",
            "edge_flags_reactant",
            "edge_flags_product",
            "edge_change",
        ],
        "absent_id": ABSENT_ID,
        "unknown_id": UNK_ID,
        "distance_unreachable_id": DISTANCE_UNREACHABLE,
    }


def _bounded_id(value: int, upper: int, vocab: FixedVocab) -> int:
    return vocab.get(str(value) if 0 <= value <= upper else "OTHER")


def _chirality_id(atom: Chem.Atom) -> int:
    name = _enum_name(atom.GetChiralTag())
    if name in {"CHI_UNSPECIFIED", "CHI_OTHER"}:
        return CHIRALITY_VOCAB.get("NONE" if name == "CHI_UNSPECIFIED" else "OTHER")
    if name == "CHI_TETRAHEDRAL_CW":
        return CHIRALITY_VOCAB.get("CW")
    if name == "CHI_TETRAHEDRAL_CCW":
        return CHIRALITY_VOCAB.get("CCW")
    return CHIRALITY_VOCAB.get("OTHER")


def atom_feature_ids(atom: Chem.Atom | None) -> list[int]:
    if atom is None:
        return [ABSENT_ID] * len(ATOM_FEATURE_COLUMNS)
    atomic_number = atom.GetAtomicNum()
    hybridization = _enum_name(atom.GetHybridization())
    if hybridization not in {"UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP3D", "SP3D2"}:
        hybridization = "OTHER"
    return [
        ATOM_NUMBER_VOCAB.get(str(atomic_number)),
        _chirality_id(atom),
        _bounded_id(int(atom.GetDegree()), 6, DEGREE_VOCAB),
        CHARGE_VOCAB.get(str(atom.GetFormalCharge()) if -5 <= atom.GetFormalCharge() <= 5 else "OTHER"),
        _bounded_id(int(atom.GetTotalNumHs()), 4, HYDROGEN_VOCAB),
        _bounded_id(int(atom.GetNumRadicalElectrons()), 4, RADICAL_VOCAB),
        HYBRIDIZATION_VOCAB.get(hybridization),
        BINARY_VOCAB.get("TRUE" if atom.GetIsAromatic() else "FALSE"),
        BINARY_VOCAB.get("TRUE" if atom.IsInRing() else "FALSE"),
    ]


def _bond_type_label(bond: Chem.Bond | None) -> str:
    if bond is None:
        return "NO_BOND"
    name = _enum_name(bond.GetBondType())
    return name if name in {"SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"} else "OTHER"


def _bond_stereo_label(bond: Chem.Bond | None) -> str:
    if bond is None:
        return "NONE"
    name = _enum_name(bond.GetStereo())
    if name.startswith("STEREO"):
        name = name[6:]
    return name if name in {"NONE", "ANY", "Z", "E", "CIS", "TRANS"} else "OTHER"


def bond_feature_ids(bond: Chem.Bond | None) -> tuple[list[int], list[int]]:
    """Return [type, stereo] categories and [conjugated, ring] flags."""
    if bond is None:
        return [BOND_TYPE_VOCAB.get("NO_BOND"), BOND_STEREO_VOCAB.get("NONE")], [0, 0]
    return [
        BOND_TYPE_VOCAB.get(_bond_type_label(bond)),
        BOND_STEREO_VOCAB.get(_bond_stereo_label(bond)),
    ], [int(bond.GetIsConjugated()), int(bond.IsInRing())]


def _parse_side(side_smiles: str, side_name: str) -> tuple[dict[int, Chem.Atom], dict[tuple[int, int], Chem.Bond]]:
    if not side_smiles:
        raise ValueError(f"{side_name} side is empty")
    atoms: dict[int, Chem.Atom] = {}
    bonds: dict[tuple[int, int], Chem.Bond] = {}
    for component_index, component in enumerate(side_smiles.split(".")):
        mol = Chem.MolFromSmiles(component)
        if mol is None:
            raise ValueError(f"RDKit failed to parse {side_name} component {component_index}")
        for atom in mol.GetAtoms():
            map_num = int(atom.GetAtomMapNum())
            if map_num <= 0:
                raise ValueError(f"{side_name} component {component_index} contains atom without atom map")
            if map_num in atoms:
                raise ValueError(f"duplicate atom map {map_num} on {side_name} side")
            atoms[map_num] = atom
        for bond in mol.GetBonds():
            map_i, map_j = int(bond.GetBeginAtom().GetAtomMapNum()), int(bond.GetEndAtom().GetAtomMapNum())
            key = (min(map_i, map_j), max(map_i, map_j))
            if key in bonds:
                raise ValueError(f"duplicate bond between atom maps {key} on {side_name} side")
            bonds[key] = bond
    return atoms, bonds


def parse_mapped_reaction(
    reaction_smiles: str,
) -> tuple[
    dict[int, Chem.Atom], dict[tuple[int, int], Chem.Bond], dict[int, Chem.Atom], dict[tuple[int, int], Chem.Bond]
]:
    """Parse mapped reactants and products, ignoring the reagent field."""
    if not reaction_smiles:
        raise ValueError("reaction_smiles is empty")
    fields = reaction_smiles.split(">")
    if len(fields) != 3:
        raise ValueError("reaction_smiles must have reactants>>products or reactants>reagents>products")
    reactant_smiles, _reagents, product_smiles = fields
    return (*_parse_side(reactant_smiles, "reactant"), *_parse_side(product_smiles, "product"))


def _change_label(reactant: Chem.Bond | None, product: Chem.Bond | None) -> str:
    if reactant is None:
        return "FORMED"
    if product is None:
        return "BROKEN"
    # Bond stereo is an edge feature but not a bond-order reaction-center event.
    if _bond_type_label(reactant) != _bond_type_label(product):
        return "ORDER_CHANGED"
    return "UNCHANGED"


def _center_distances(
    node_maps: list[int], edge_keys: Iterable[tuple[int, int]], center_maps: set[int]
) -> dict[int, int | None]:
    adjacency: dict[int, list[int]] = defaultdict(list)
    for map_i, map_j in edge_keys:
        adjacency[map_i].append(map_j)
        adjacency[map_j].append(map_i)
    distance: dict[int, int | None] = {map_num: None for map_num in node_maps}
    queue: deque[int] = deque()
    for map_num in center_maps:
        distance[map_num] = 0
        queue.append(map_num)
    while queue:
        current = queue.popleft()
        assert distance[current] is not None
        for neighbor in adjacency[current]:
            if distance[neighbor] is None:
                distance[neighbor] = distance[current] + 1
                queue.append(neighbor)
    return distance


def _distance_category(distance: int | None) -> int:
    if distance is None:
        return DISTANCE_UNREACHABLE
    return min(distance, 8)


def build_dual_state_graph(record: dict[str, Any], include_sequence: bool = True) -> dict[str, Any]:
    """Build a graph over the union of mapped reactant and product atoms."""
    reaction_id = str(record["reaction_id"])
    reaction_smiles = str(record["reaction_smiles"])
    reactant_atoms, reactant_bonds, product_atoms, product_bonds = parse_mapped_reaction(reaction_smiles)

    node_maps = sorted(set(reactant_atoms) | set(product_atoms))
    edge_keys = sorted(set(reactant_bonds) | set(product_bonds))
    if not node_maps:
        raise ValueError("reaction has no mapped atoms")
    map_to_node = {map_num: index for index, map_num in enumerate(node_maps)}
    change_by_edge = {edge: _change_label(reactant_bonds.get(edge), product_bonds.get(edge)) for edge in edge_keys}
    changed_edges = [edge for edge, label in change_by_edge.items() if label != "UNCHANGED"]
    center_maps = {map_num for edge in changed_edges for map_num in edge}
    broken_endpoints = {map_num for edge in edge_keys if change_by_edge[edge] == "BROKEN" for map_num in edge}
    formed_endpoints = {map_num for edge in edge_keys if change_by_edge[edge] == "FORMED" for map_num in edge}
    order_endpoints = {map_num for edge in edge_keys if change_by_edge[edge] == "ORDER_CHANGED" for map_num in edge}
    distances = _center_distances(node_maps, edge_keys, center_maps)

    node_reactant = torch.tensor([atom_feature_ids(reactant_atoms.get(m)) for m in node_maps], dtype=torch.int64)
    node_product = torch.tensor([atom_feature_ids(product_atoms.get(m)) for m in node_maps], dtype=torch.int64)
    node_present = torch.tensor(
        [[int(m in reactant_atoms), int(m in product_atoms)] for m in node_maps], dtype=torch.uint8
    )
    node_flags = torch.tensor(
        [
            [
                int(m in center_maps),
                int(m in broken_endpoints),
                int(m in formed_endpoints),
                int(m in order_endpoints),
                int(distances[m] is not None),
                int(m in center_maps),
            ]
            for m in node_maps
        ],
        dtype=torch.uint8,
    )
    node_distance = torch.tensor([_distance_category(distances[m]) for m in node_maps], dtype=torch.int64)

    directed_index: list[list[int]] = []
    edge_reactant: list[list[int]] = []
    edge_product: list[list[int]] = []
    edge_flags: list[list[int]] = []
    edge_flags_reactant: list[list[int]] = []
    edge_flags_product: list[list[int]] = []
    edge_change: list[int] = []
    for map_i, map_j in edge_keys:
        r_cat, r_flag = bond_feature_ids(reactant_bonds.get((map_i, map_j)))
        p_cat, p_flag = bond_feature_ids(product_bonds.get((map_i, map_j)))
        merged_flags = [int(bool(r_flag[0] or p_flag[0])), int(bool(r_flag[1] or p_flag[1]))]
        change = EDGE_CHANGE_VOCAB.get(change_by_edge[(map_i, map_j)])
        for source, target in ((map_i, map_j), (map_j, map_i)):
            directed_index.append([map_to_node[source], map_to_node[target]])
            edge_reactant.append(r_cat)
            edge_product.append(p_cat)
            edge_flags.append(merged_flags)
            edge_flags_reactant.append(r_flag)
            edge_flags_product.append(p_flag)
            edge_change.append(change)

    sample = {
        "reaction_id": reaction_id,
        "node_map_numbers": torch.tensor(node_maps, dtype=torch.int64),
        "reaction_center_atoms": torch.tensor(sorted(center_maps), dtype=torch.int64),
        "node_cat_reactant": node_reactant,
        "node_cat_product": node_product,
        "node_present": node_present,
        "node_flags": node_flags,
        "node_distance": node_distance,
        "edge_index": torch.tensor(directed_index, dtype=torch.int64).t().contiguous()
        if directed_index
        else torch.empty((2, 0), dtype=torch.int64),
        "edge_cat_reactant": torch.tensor(edge_reactant, dtype=torch.int64)
        if edge_reactant
        else torch.empty((0, 2), dtype=torch.int64),
        "edge_cat_product": torch.tensor(edge_product, dtype=torch.int64)
        if edge_product
        else torch.empty((0, 2), dtype=torch.int64),
        "edge_flags": torch.tensor(edge_flags, dtype=torch.uint8)
        if edge_flags
        else torch.empty((0, 2), dtype=torch.uint8),
        "edge_flags_reactant": torch.tensor(edge_flags_reactant, dtype=torch.uint8)
        if edge_flags_reactant
        else torch.empty((0, 2), dtype=torch.uint8),
        "edge_flags_product": torch.tensor(edge_flags_product, dtype=torch.uint8)
        if edge_flags_product
        else torch.empty((0, 2), dtype=torch.uint8),
        "edge_change": torch.tensor(edge_change, dtype=torch.int64),
        "num_nodes": len(node_maps),
        "num_edges": len(directed_index),
        "num_undirected_edges": len(edge_keys),
    }
    if include_sequence:
        sample["sequence_id"] = str(record["sequence_id"])
        sample["sequence"] = str(record["sequence"])
    validate_graph_sample(sample, reaction_smiles)
    return sample


def validate_graph_sample(sample: dict[str, Any], reaction_smiles: str | None = None) -> None:
    """Validate numerical layout and, optionally, exact SMILES-derived topology."""
    required_tensors = {
        "node_cat_reactant": (torch.int64, 2),
        "node_cat_product": (torch.int64, 2),
        "node_present": (torch.uint8, 2),
        "node_flags": (torch.uint8, 2),
        "node_distance": (torch.int64, 1),
        "edge_index": (torch.int64, 2),
        "edge_cat_reactant": (torch.int64, 2),
        "edge_cat_product": (torch.int64, 2),
        "edge_flags": (torch.uint8, 2),
        "edge_change": (torch.int64, 1),
        "edge_flags_reactant": (torch.uint8, 2),
        "edge_flags_product": (torch.uint8, 2),
    }
    for key, (dtype, ndim) in required_tensors.items():
        value = sample.get(key)
        if not isinstance(value, torch.Tensor) or value.dtype != dtype or value.ndim != ndim:
            raise ValueError(f"{key} must be a {dtype} tensor with {ndim} dimensions")
    n, e = int(sample["num_nodes"]), int(sample["num_edges"])
    if sample["node_cat_reactant"].shape != (n, 9) or sample["node_cat_product"].shape != (n, 9):
        raise ValueError("node categorical tensors must have shape [N, 9]")
    if sample["node_present"].shape != (n, 2) or sample["node_flags"].shape != (n, 6):
        raise ValueError("node presence/flag tensor shapes are invalid")
    if sample["node_distance"].shape != (n,) or sample["edge_index"].shape != (2, e):
        raise ValueError("node distance or edge index shape is invalid")
    if sample["edge_cat_reactant"].shape != (e, 2) or sample["edge_cat_product"].shape != (e, 2):
        raise ValueError("edge categorical tensor shapes are invalid")
    if sample["edge_flags"].shape != (e, 2) or sample["edge_change"].shape != (e,):
        raise ValueError("edge flag/change tensor shapes are invalid")
    if sample["edge_flags_reactant"].shape != (e, 2) or sample["edge_flags_product"].shape != (e, 2):
        raise ValueError("state-specific edge flag tensor shapes are invalid")
    if e % 2:
        raise ValueError("every undirected edge must expand to two directed edges")
    pairs = [tuple(pair) for pair in sample["edge_index"].t().tolist()]
    pair_set = set(pairs)
    if any((target, source) not in pair_set for source, target in pairs):
        raise ValueError("edge_index is missing a reverse directed edge")
    if torch.any(sample["node_distance"] == DISTANCE_UNREACHABLE) and torch.any(
        sample["node_flags"][sample["node_distance"] == DISTANCE_UNREACHABLE, 4] != 0
    ):
        raise ValueError("unreachable nodes must have distance_reachable=0")
    if reaction_smiles is None:
        return

    reactant_atoms, reactant_bonds, product_atoms, product_bonds = parse_mapped_reaction(reaction_smiles)
    expected_maps = sorted(set(reactant_atoms) | set(product_atoms))
    if sample["node_map_numbers"].tolist() != expected_maps or n != len(expected_maps):
        raise ValueError("node maps are not the reactant/product atom-map union")
    expected_edges = sorted(set(reactant_bonds) | set(product_bonds))
    node_maps = sample["node_map_numbers"].tolist()
    map_to_node = {map_num: index for index, map_num in enumerate(node_maps)}
    expected_directed = {(map_to_node[a], map_to_node[b]) for a, b in expected_edges} | {
        (map_to_node[b], map_to_node[a]) for a, b in expected_edges
    }
    if pair_set != expected_directed:
        raise ValueError("graph edges are not the reactant/product bond union")
    expected_center_set = {
        atom
        for edge in expected_edges
        if _change_label(reactant_bonds.get(edge), product_bonds.get(edge)) != "UNCHANGED"
        for atom in edge
    }
    expected_center = sorted(expected_center_set)
    if sample["reaction_center_atoms"].tolist() != expected_center:
        raise ValueError("reaction-center endpoints do not match changed mapped bonds")
    distances = _center_distances(node_maps, expected_edges, expected_center_set)
    broken = {
        atom
        for edge in expected_edges
        if _change_label(reactant_bonds.get(edge), product_bonds.get(edge)) == "BROKEN"
        for atom in edge
    }
    formed = {
        atom
        for edge in expected_edges
        if _change_label(reactant_bonds.get(edge), product_bonds.get(edge)) == "FORMED"
        for atom in edge
    }
    ordered = {
        atom
        for edge in expected_edges
        if _change_label(reactant_bonds.get(edge), product_bonds.get(edge)) == "ORDER_CHANGED"
        for atom in edge
    }
    for node_index, map_num in enumerate(node_maps):
        expected_present = [int(map_num in reactant_atoms), int(map_num in product_atoms)]
        expected_flags = [
            int(map_num in expected_center_set),
            int(map_num in broken),
            int(map_num in formed),
            int(map_num in ordered),
            int(distances[map_num] is not None),
            int(map_num in expected_center_set),
        ]
        if sample["node_present"][node_index].tolist() != expected_present:
            raise ValueError("node presence mask does not match reaction sides")
        if sample["node_flags"][node_index].tolist() != expected_flags:
            raise ValueError("node reaction flags do not match changed-bond endpoints")
        if sample["node_distance"][node_index].item() != _distance_category(distances[map_num]):
            raise ValueError("node distance does not match the union-graph reaction-center distance")
        for category_tensor, atom in (
            (sample["node_cat_reactant"], reactant_atoms.get(map_num)),
            (sample["node_cat_product"], product_atoms.get(map_num)),
        ):
            if atom is None and category_tensor[node_index].tolist() != [ABSENT_ID] * len(ATOM_FEATURE_COLUMNS):
                raise ValueError("a missing atom state must use all-ABSENT categorical features")
    for edge_index, (source, target) in enumerate(pairs):
        map_i, map_j = sorted((node_maps[source], node_maps[target]))
        key = (map_i, map_j)
        r_cat, r_flags = bond_feature_ids(reactant_bonds.get(key))
        p_cat, p_flags = bond_feature_ids(product_bonds.get(key))
        if (
            sample["edge_cat_reactant"][edge_index].tolist() != r_cat
            or sample["edge_cat_product"][edge_index].tolist() != p_cat
        ):
            raise ValueError("edge categories do not match atom-mapped reaction SMILES")
        if (
            sample["edge_flags_reactant"][edge_index].tolist() != r_flags
            or sample["edge_flags_product"][edge_index].tolist() != p_flags
        ):
            raise ValueError("state-specific edge flags do not match atom-mapped reaction SMILES")
        if sample["edge_flags"][edge_index].tolist() != [
            int(bool(r_flags[0] or p_flags[0])),
            int(bool(r_flags[1] or p_flags[1])),
        ]:
            raise ValueError("compact edge flags must equal the union of state-specific flags")
        if sample["edge_change"][edge_index].item() != EDGE_CHANGE_VOCAB.get(
            _change_label(reactant_bonds.get(key), product_bonds.get(key))
        ):
            raise ValueError("edge change type does not match atom-mapped reaction SMILES")


AA = Chem.MolFromSmarts("[N;D1]-[C;X4]-[C;X3](=[O;X1])-[O;H1,-1]")


@lru_cache(maxsize=100000)
def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("unparseable_structure")
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        raise ValueError("generic_or_polymeric_structure")
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def amino_to_keto(mol):
    result = []
    for match in mol.GetSubstructMatches(AA):
        n, c = match[:2]
        edit = Chem.RWMol(mol)
        a = edit.GetAtomWithIdx(n)
        a.SetAtomicNum(8)
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(True)
        a = edit.GetAtomWithIdx(c)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        a.SetNumExplicitHs(max(0, mol.GetAtomWithIdx(c).GetTotalNumHs() - 1))
        a.SetNoImplicit(True)
        edit.GetBondBetweenAtoms(n, c).SetBondType(Chem.BondType.DOUBLE)
        try:
            Chem.SanitizeMol(edit)
            result.append((edit.GetMol(), n))
        except Exception:
            pass
    return result


def transamination_map(rxn):
    """Exact transformed-molecule matching conserves both carbon skeletons."""
    sides = [[Chem.MolFromSmiles(s) for s in side.split(".")] for side in rxn.split(">>")]
    r, p = sides
    forward = []
    back = []
    for i, m in enumerate(r):
        for transformed, n in amino_to_keto(m):
            for j, other in enumerate(p):
                if canonical(Chem.MolToSmiles(transformed)) != canonical(Chem.MolToSmiles(other)):
                    continue
                match = other.GetSubstructMatch(transformed, useChirality=True)
                if len(match) == m.GetNumAtoms():
                    forward.append((i, j, n, match))
    for j, m in enumerate(p):
        for transformed, n in amino_to_keto(m):
            for i, other in enumerate(r):
                if canonical(Chem.MolToSmiles(transformed)) != canonical(Chem.MolToSmiles(other)):
                    continue
                match = other.GetSubstructMatch(transformed, useChirality=True)
                if len(match) == m.GetNumAtoms():
                    back.append((i, j, n, match))
    candidates = []
    for f, b in itertools.product(forward, back):
        if f[0] == b[0] or f[1] == b[1]:
            continue
        rr = [i for i in range(len(r)) if i not in (f[0], b[0])]
        pp = [j for j in range(len(p)) if j not in (f[1], b[1])]
        if Counter(Chem.MolToSmiles(r[i]) for i in rr) == Counter(Chem.MolToSmiles(p[j]) for j in pp):
            candidates.append((f, b, rr, pp))
    if len(candidates) != 1:
        return None
    f, b, rr, pp = candidates[0]
    num = 1
    for m in r:
        for a in m.GetAtoms():
            a.SetAtomMapNum(num)
            num += 1
    for i, j in enumerate(f[3]):
        p[f[1]].GetAtomWithIdx(j).SetAtomMapNum(r[f[0]].GetAtomWithIdx(i).GetAtomMapNum())
    for j, i in enumerate(b[3]):
        p[b[1]].GetAtomWithIdx(j).SetAtomMapNum(r[b[0]].GetAtomWithIdx(i).GetAtomMapNum())
    p[f[1]].GetAtomWithIdx(f[3][f[2]]).SetAtomMapNum(r[b[0]].GetAtomWithIdx(b[3][b[2]]).GetAtomMapNum())
    p[b[1]].GetAtomWithIdx(b[2]).SetAtomMapNum(r[f[0]].GetAtomWithIdx(f[2]).GetAtomMapNum())
    for i in rr:
        key = canonical(Chem.MolToSmiles(r[i]))
        j = next(j for j in pp if canonical(Chem.MolToSmiles(p[j])) == key)
        query = Chem.Mol(r[i])
        for a in query.GetAtoms():
            a.SetAtomMapNum(0)
        match = p[j].GetSubstructMatch(query, useChirality=True)
        for a, k in enumerate(match):
            p[j].GetAtomWithIdx(k).SetAtomMapNum(r[i].GetAtomWithIdx(a).GetAtomMapNum())
        pp.remove(j)
    return ">>".join(".".join(Chem.MolToSmiles(m) for m in side) for side in sides)


def center(mapped):
    atoms = []
    bonds = []
    for side in mapped.split(">>"):
        mol = Chem.MolFromSmiles(side)
        amap = {}
        bmap = {}
        for a in mol.GetAtoms():
            n = a.GetAtomMapNum()
            if n <= 0 or n in amap:
                raise ValueError("invalid_atom_map_ids")
            amap[n] = a
        for b in mol.GetBonds():
            key = tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())))
            bmap[key] = (str(b.GetBondType()), str(b.GetStereo()))
        atoms.append(amap)
        bonds.append(bmap)
    shared = set(atoms[0]) & set(atoms[1])
    if any(
        (atoms[0][n].GetAtomicNum(), atoms[0][n].GetIsotope()) != (atoms[1][n].GetAtomicNum(), atoms[1][n].GetIsotope())
        for n in shared
    ):
        raise ValueError("element_mismatch")
    changes = [
        dict(atoms=list(k), before=bonds[0].get(k), after=bonds[1].get(k))
        for k in sorted(set(bonds[0]) | set(bonds[1]))
        if bonds[0].get(k) != bonds[1].get(k)
    ]
    nodes = {n for c in changes for n in c["atoms"]}
    # CIP labels avoid false changes caused only by atom-order-dependent CW/CCW.
    for n in shared:

        def state(a):
            return (a.GetFormalCharge(), a.GetTotalNumHs(), a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else "")

        if state(atoms[0][n]) != state(atoms[1][n]):
            nodes.add(n)
    nodes.update(set(atoms[0]) ^ set(atoms[1]))
    return sorted(nodes), changes, atoms


def project(record, mapped):
    result = []
    for side, needed in zip(mapped.split(">>"), record["principal_components"]):
        counts = Counter(needed)
        components = []
        for s in side.split("."):
            key = canonical(s)
            if counts[key] > 0:
                components.append(s)
                counts[key] -= 1
        if any(counts.values()):
            raise ValueError("principal_projection_mismatch")
        result.append(".".join(components))
    return ">>".join(result)


def check(record, mapped, method, confidence=None):
    # Assign distinct map IDs to unmapped protons.
    mols = [Chem.MolFromSmiles(side) for side in mapped.split(">>")]
    next_id = max(a.GetAtomMapNum() for m in mols for a in m.GetAtoms()) + 1
    for mol in mols:
        for a in mol.GetAtoms():
            if a.GetAtomMapNum() == 0:
                if a.GetAtomicNum() != 1:
                    raise ValueError("unmapped_heavy_atom")
                a.SetAtomMapNum(next_id)
                next_id += 1
    mapped = ">>".join(Chem.MolToSmiles(m) for m in mols)
    original = [".".join(sorted(canonical(s) for s in side.split("."))) for side in mapped.split(">>")]
    if ">>".join(original) != record["full_reaction_smiles"]:
        raise ValueError("mapper_changed_chemistry")
    nodes, changes, _ = center(mapped)
    if method == "rxnmapper" and any(ec.startswith("2.6.") for ec in record["rhea_ecs"]):
        raise ValueError("transamination_without_unique_skeleton_mapping")
    principal = project(record, mapped)
    retained = {a.GetAtomMapNum() for side in principal.split(">>") for a in Chem.MolFromSmiles(side).GetAtoms()}
    local = sorted(set(nodes) & retained)
    if not local:
        raise ValueError("no_projected_reaction_center")
    return dict(
        status="ok",
        method=method,
        confidence=confidence,
        full_mapped_smiles=mapped,
        principal_mapped_smiles=principal,
        full_center_maps=nodes,
        principal_center_maps=local,
        bond_changes=changes,
    )


def global_graph(smiles):
    nodes = []
    sides = []
    components = []
    edges = []
    categories = []
    flags = []
    component = 0
    for side, s in enumerate(smiles.split(">>")):
        for part in s.split("."):
            mol = Chem.MolFromSmiles(part)
            offset = len(nodes)
            assert mol is not None and all(a.GetAtomMapNum() == 0 for a in mol.GetAtoms())
            nodes.extend(atom_feature_ids(a) for a in mol.GetAtoms())
            sides.extend([side] * mol.GetNumAtoms())
            components.extend([component] * mol.GetNumAtoms())
            component += 1
            for b in mol.GetBonds():
                cat, flag = bond_feature_ids(b)
                a = b.GetBeginAtomIdx() + offset
                c = b.GetEndAtomIdx() + offset
                edges.extend([[a, c], [c, a]])
                categories.extend([cat, cat])
                flags.extend([flag, flag])
    return dict(
        node_cat=torch.tensor(nodes, dtype=torch.long),
        node_side=torch.tensor(sides, dtype=torch.long),
        node_component=torch.tensor(components, dtype=torch.long),
        edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous(),
        edge_cat=torch.tensor(categories, dtype=torch.long).reshape(-1, 2),
        edge_flags=torch.tensor(flags, dtype=torch.uint8).reshape(-1, 2),
    )


def local_graph(record, mapping):
    graph = build_dual_state_graph(
        dict(reaction_id=record["reaction_id"], reaction_smiles=mapping["principal_mapped_smiles"]),
        include_sequence=False,
    )
    maps = graph["node_map_numbers"].tolist()
    centers = set(mapping["principal_center_maps"])
    change = {tuple(c["atoms"]): c for c in mapping["bond_changes"]}
    broken = set()
    formed = set()
    ordered = set()
    for key, c in change.items():
        if c["before"] is None:
            formed.update(key)
        elif c["after"] is None:
            broken.update(key)
        elif c["before"][0] != c["after"][0]:
            ordered.update(key)
    edgekeys = {(min(maps[a], maps[b]), max(maps[a], maps[b])) for a, b in graph["edge_index"].t().tolist()}
    distance = _center_distances(maps, edgekeys, centers)
    graph["reaction_center_atoms"] = torch.tensor(sorted(centers), dtype=torch.long)
    graph["node_flags"] = torch.tensor(
        [
            [
                int(m in centers),
                int(m in broken),
                int(m in formed),
                int(m in ordered),
                int(distance[m] is not None),
                int(m in centers),
            ]
            for m in maps
        ],
        dtype=torch.uint8,
    )
    graph["node_distance"] = torch.tensor([_distance_category(distance[m]) for m in maps], dtype=torch.long)
    for i, (a, b) in enumerate(graph["edge_index"].t().tolist()):
        c = change.get(tuple(sorted((maps[a], maps[b]))))
        label = "UNCHANGED"
        if c:
            if c["before"] is None:
                label = "FORMED"
            elif c["after"] is None:
                label = "BROKEN"
            elif c["before"][0] != c["after"][0]:
                label = "ORDER_CHANGED"
        graph["edge_change"][i] = EDGE_CHANGE_VOCAB.get(label)
    graph["local_radius2_mask"] = graph["node_distance"] <= 2
    validate_graph_sample(graph)
    assert centers <= set(maps) and graph["local_radius2_mask"].any()
    return graph


UNCHARGER = rdMolStandardize.Uncharger()


@lru_cache(maxsize=100000)
def role_key(smiles):
    return Chem.MolToSmiles(UNCHARGER.uncharge(Chem.MolFromSmiles(smiles)), isomericSmiles=True)


@lru_cache(maxsize=100000)
def organic(smiles):
    return any(a.GetAtomicNum() == 6 for a in Chem.MolFromSmiles(smiles).GetAtoms())


def main_view(sides, names):
    kept = [list(s) for s in sides]
    removed = []

    def remove(side, s, reason):
        kept[side].remove(s)
        removed.append({"side": side, "smiles": s, "names": sorted(names.get(role_key(s), [])), "reason": reason})

    for s, n in (Counter(kept[0]) & Counter(kept[1])).items():
        for _ in range(n):
            remove(0, s, "unchanged_spectator")
            remove(1, s, "unchanged_spectator")
    if not all(kept):
        return kept, removed
    # Neutralization is used only for matching compound names.
    families = [
        {"ATP", "ADP", "AMP"},
        {"GTP", "GDP", "GMP"},
        {"UTP", "UDP", "UMP"},
        {"CTP", "CDP", "CMP"},
        {"NAD(+)", "NADH"},
        {"NADP(+)", "NADPH"},
        {"FAD", "FADH2"},
        {"FMN", "FMNH2"},
        {
            "S-adenosyl-L-methionine",
            "(S)-S-adenosyl-L-methionine",
            "(R)-S-adenosyl-L-methionine",
            "S-adenosyl-L-homocysteine",
        },
    ]
    for family in families:
        helper = [[s for s in side if names.get(role_key(s), set()) & family] for side in kept]
        rest = [[s for s in side if not names.get(role_key(s), set()) & family] for side in kept]
        if all(helper) and all(any(organic(s) for s in side) for side in rest) and Counter(rest[0]) != Counter(rest[1]):
            for side in range(2):
                for s in helper[side]:
                    remove(side, s, "paired_cofactor_with_other_organic_transformation")
    small = {"H2O", "H(+)", "phosphate", "diphosphate", "O2", "H2O2"}
    rest = [[s for s in side if not names.get(role_key(s), set()) & small] for side in kept]
    if all(any(organic(s) for s in side) for side in rest) and Counter(rest[0]) != Counter(rest[1]):
        for side in range(2):
            for s in list(kept[side]):
                if names.get(role_key(s), set()) & small:
                    remove(side, s, "small_auxiliary_with_other_organic_transformation")
    return [sorted(s) for s in kept], removed
