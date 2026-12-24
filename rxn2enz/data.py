"""Input records, graph batches, and reaction-stratified training plans."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .decoder import AA, sequence_batch
from .encoder import collate_reaction_graphs


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_sequence(sequence, max_aa=1020):
    return bool(sequence) and len(sequence) <= max_aa and set(sequence) <= set(AA)


def canonical_reaction(smiles):
    from .reaction_graph import canonical
    sides = smiles.split(">>")
    if len(sides) != 2 or not all(sides):
        raise ValueError("Expected reactants>>products with two nonempty sides")
    return ">>".join(".".join(sorted(canonical(part) for part in side.split("."))) for side in sides)


def build_graph(record, mapper=None):
    """Use the explicitly supplied principal view and complete-reaction mapping."""
    from .reaction_graph import check, global_graph, local_graph, transamination_map
    full = canonical_reaction(record["full_reaction_smiles"])
    principal = canonical_reaction(record["principal_reaction_smiles"])
    parts = [side.split(".") for side in principal.split(">>")]
    if any(Counter(p) - Counter(f.split(".")) for p, f in zip(parts, full.split(">>"))):
        raise ValueError("Principal components must occur in the complete reaction")
    row = dict(record, full_reaction_smiles=full, principal_components=parts,
               rhea_ecs=record.get("target_ecs", []))
    global_view = global_graph(principal)
    local_view = None
    reason = record.get("local_unavailable_reason")
    if record.get("local_available") is not False:
        mapped = record.get("full_mapped_smiles")
        method = record.get("mapping_method", "provided")
        confidence = record.get("mapping_confidence")
        if mapped is None:
            if mapper is None:
                raise ValueError("Supply full_mapped_smiles, --map, or local_available=false with a reason")
            mapped = transamination_map(full)
            method = "carbon_skeleton_transamination"
            if mapped is None:
                method = "rxnmapper"
                if len(mapper.tokenizer.tokenize(full)) > 510:
                    reason = "rxnmapper_token_limit"
                else:
                    result = mapper.get_attention_guided_atom_maps([full])[0]
                    mapped, confidence = result["mapped_rxn"], result["confidence"]
        if mapped is not None:
            try:
                local_view = local_graph(row, check(row, mapped, method, confidence))
            except ValueError as error:
                if record.get("full_mapped_smiles") is not None:
                    raise
                reason = str(error)
    if local_view is None and not reason:
        raise ValueError("An unavailable local graph requires an explicit reason")
    return dict(reaction_id=record["reaction_id"], global_graph=global_view, local_graph=local_view,
                local_available=local_view is not None, local_unavailable_reason=reason)


def as_dual(graph, vocab):
    n = len(graph["node_cat"])
    e = graph["edge_index"].shape[1]
    r = graph["node_side"] == 0
    p = ~r
    er = r[graph["edge_index"][0]]
    ep = ~er
    absent = torch.zeros_like(graph["node_cat"])
    no_bond = torch.zeros_like(graph["edge_cat"])
    no_bond[:, 0] = vocab["bond_type"].index("NO_BOND")
    no_bond[:, 1] = vocab["bond_stereo"].index("NONE")
    return dict(num_nodes=n, node_cat_reactant=torch.where(r[:, None], graph["node_cat"], absent),
                node_cat_product=torch.where(p[:, None], graph["node_cat"], absent),
                node_present=torch.stack([r, p], -1).byte(), node_flags=torch.zeros(n, 6, dtype=torch.uint8),
                node_distance=torch.full((n,), 9, dtype=torch.long), edge_index=graph["edge_index"],
                edge_cat_reactant=torch.where(er[:, None], graph["edge_cat"], no_bond),
                edge_cat_product=torch.where(ep[:, None], graph["edge_cat"], no_bond),
                edge_flags=graph["edge_flags"], edge_flags_reactant=graph["edge_flags"] * er[:, None],
                edge_flags_product=graph["edge_flags"] * ep[:, None],
                edge_change=torch.full((e,), vocab["edge_change"].index("UNCHANGED"), dtype=torch.long))


class GraphStore:
    def __init__(self, artifact):
        self.vocab = artifact["metadata"]
        self.graphs = {row["reaction_id"]: row for row in artifact["graphs"]}
        if len(self.graphs) != len(artifact["graphs"]):
            raise ValueError("Duplicate reaction IDs")
        self.global_graphs = {rid: as_dual(row["global_graph"], self.vocab) for rid, row in self.graphs.items()}

    @classmethod
    def load(cls, path):
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    def batch(self, ids, device="cpu"):
        globals_ = [self.global_graphs[rid] for rid in ids]
        rows = [self.graphs[rid] for rid in ids]
        available = [row["local_available"] for row in rows]
        graphs = globals_ + [row["local_graph"] if row["local_available"] else g for row, g in zip(rows, globals_)]
        batch = collate_reaction_graphs(graphs)
        width = max(g["num_nodes"] for g in graphs)
        total = sum(g["num_nodes"] for g in graphs)
        padded = torch.full((len(graphs), width), total, dtype=torch.long)
        valid = torch.zeros_like(padded, dtype=torch.bool)
        local = torch.zeros(len(graphs), width + 1, dtype=torch.bool)
        offset = 0
        for i, g in enumerate(graphs):
            count = g["num_nodes"]
            padded[i, :count] = torch.arange(offset, offset + count)
            valid[i, :count] = True
            local[i, :count] = g["node_distance"] <= 2
            local[i, -1] = not local[i, :count].any()
            offset += count
        batch.update(padded_indices=padded, node_valid=valid, local_valid=local,
                     local_available=torch.tensor(available, dtype=torch.bool))
        return {key: value.to(device) for key, value in batch.items()}


def build_artifact(records, mapper=None, compound_names=None):
    from .reaction_graph import main_view, vocabulary_metadata
    vocab = vocabulary_metadata()
    graphs = []
    for row in records:
        if not row.get("principal_reaction_smiles"):
            if compound_names is None:
                raise ValueError("Supply a principal reaction or the Rhea compound-name mapping")
            full = canonical_reaction(row["full_reaction_smiles"])
            sides, _ = main_view([side.split(".") for side in full.split(">>")], compound_names)
            if not all(sides) or sides[0] == sides[1]:
                raise ValueError(f"No principal transformation for {row['reaction_id']}")
            row = dict(row, principal_reaction_smiles=">>".join(".".join(side) for side in sides))
        graphs.append(build_graph(row, mapper))
    return dict(metadata=vocab, graphs=graphs)


def read_pairs(path, proteins=None, isolation_groups=None):
    """Read normalized JSONL or the paired/protein Parquet tables of the release."""
    if Path(path).suffix != ".parquet":
        return [row for row in read_jsonl(path) if row.get("split", "train") == "train"]
    if proteins is None:
        raise ValueError("Parquet pairs require --proteins")
    import duckdb
    with duckdb.connect() as db:
        db.read_parquet(str(path)).create_view("pairs")
        db.read_parquet(str(proteins)).create_view("proteins")
        if isolation_groups is not None:
            db.read_parquet(str(isolation_groups)).create_view("groups")
            query = """SELECT p.reaction_id, p.sequence_id, s.sequence, g.isolation_group
                       FROM pairs p JOIN proteins s USING(sequence_id) JOIN groups g USING(reaction_id)
                       WHERE p.split='train' ORDER BY p.reaction_id,p.sequence_id"""
        else:
            query = """SELECT p.reaction_id, p.sequence_id, s.sequence
                       FROM pairs p JOIN proteins s USING(sequence_id)
                       WHERE p.split='train' ORDER BY p.reaction_id,p.sequence_id"""
        cursor = db.execute(query)
        keys = [column[0] for column in cursor.description]
        rows = []
        while chunk := cursor.fetchmany(50000):
            rows.extend(dict(zip(keys, row)) for row in chunk)
        expected = db.execute("SELECT count(*) FROM pairs WHERE split='train'").fetchone()[0]
        if len(rows) != expected:
            raise ValueError("Pair join changed training membership")
        return rows


def quotas(counts, budget, rng):
    desired = budget * np.sqrt(counts) / np.sqrt(counts).sum()
    allocated = np.floor(desired).astype(np.int64)
    remainder = budget - int(allocated.sum())
    order = np.lexsort((rng.random(len(counts)), -(desired - allocated)))
    allocated[order[:remainder]] += 1
    if allocated.min() < 1:
        raise ValueError("Increase paired_draws so every reaction has a positive quota")
    return allocated


def batches(chosen, lengths, rng, batch_size):
    chosen = np.asarray(chosen, dtype=np.int64).copy()
    rng.shuffle(chosen)
    pieces = []
    for start in range(0, len(chosen), 4096):
        window = chosen[start:start + 4096]
        pieces.append(window[np.argsort(lengths[window], kind="stable")])
    ordered = np.concatenate(pieces)
    full = len(ordered) // batch_size
    complete = ordered[:full * batch_size].reshape(full, batch_size)
    rng.shuffle(complete)
    tail = ordered[full * batch_size:]
    return list(complete) + ([tail] if len(tail) else [])


def pair_groups(pairs):
    groups = defaultdict(list)
    for i, row in enumerate(pairs):
        groups[row["reaction_id"]].append(i)
    return [np.asarray(groups[rid], dtype=np.int64) for rid in sorted(groups)]


def paired_draws(groups, budget, rng, seed):
    counts = np.array([len(group) for group in groups])
    allocation = quotas(counts, budget, np.random.default_rng(seed))
    return np.concatenate([group[rng.integers(len(group), size=int(n), dtype=np.int32)] for group, n in zip(groups, allocation)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reactions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--map", action="store_true", help="Use optional RXNMapper for missing atom maps")
    parser.add_argument("--compound-names", type=Path, help="JSON object mapping compound SMILES to Rhea names")
    args = parser.parse_args()
    mapper = None
    if args.map:
        from rxnmapper import RXNMapper
        mapper = RXNMapper()
    names = None
    if args.compound_names:
        from .reaction_graph import canonical, role_key
        names = defaultdict(set)
        for smiles, labels in json.loads(args.compound_names.read_text(encoding="utf-8")).items():
            names[role_key(canonical(smiles))].update(labels)
    artifact = build_artifact(read_jsonl(args.reactions), mapper, names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)


if __name__ == "__main__":
    main()
