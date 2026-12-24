"""ESMFold confidence, TM-align comparison and structural candidate selection."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..data import read_jsonl, write_jsonl
from .sequence import is_valid, mean, reaction_macro


def hf_plddt_to_100(plddt, atom_mask):
    if not torch.isfinite(plddt).all() or not (0 <= float(plddt.min()) <= float(plddt.max()) <= 1):
        raise ValueError("Expected ESMFold pLDDT in [0, 1]")
    if float(atom_mask.sum()) <= 0:
        raise ValueError("No predicted atoms")
    scaled = plddt * 100.0
    return scaled, float((scaled * atom_mask).sum() / atom_mask.sum())


class ESMFold:
    def __init__(self, weights, device, chunk_sizes=(64, 32, 16)):
        from transformers import EsmForProteinFolding

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model = EsmForProteinFolding.from_pretrained(weights).eval().to(device)
        self.device = device
        self.chunk_sizes = chunk_sizes

    def __call__(self, sequence):
        for chunk in self.chunk_sizes:
            self.model.trunk.set_chunk_size(chunk)
            try:
                return self.fold(sequence)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        raise RuntimeError("ESMFold ran out of memory at every configured chunk size")

    def fold(self, sequence):
        from transformers.models.esm.openfold_utils import (
            OFProtein,
            atom14_to_atom37,
            to_pdb,
        )
        from transformers.models.esm.openfold_utils.residue_constants import (
            restype_order,
        )

        tokens = torch.tensor([[restype_order[a] for a in sequence]], device=self.device)
        with torch.inference_mode():
            output = self.model(tokens, num_recycles=4)
        confidence, plddt = hf_plddt_to_100(output.plddt, output.atom37_atom_exists)
        positions = atom14_to_atom37(output.positions[-1], output)
        protein = OFProtein(
            aatype=output.aatype[0].cpu().numpy(),
            atom_positions=positions[0].float().cpu().numpy(),
            atom_mask=output.atom37_atom_exists[0].cpu().numpy(),
            residue_index=(output.residue_index[0] + 1).cpu().numpy(),
            b_factors=confidence[0].float().cpu().numpy(),
        )
        return plddt, to_pdb(protein)


def ca_coordinates(path):
    amino_acids = dict(
        zip(
            "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
            "ACDEFGHIKLMNPQRSTVWY",
        )
    )
    atoms = [
        line for line in Path(path).read_text().splitlines() if line.startswith("ATOM") and line[12:16].strip() == "CA"
    ]
    if (
        not atoms
        or len({line[21] for line in atoms}) != 1
        or len({(line[21], line[22:27]) for line in atoms}) != len(atoms)
    ):
        raise ValueError("Expected one protein chain with one C-alpha coordinate per residue")
    sequence = "".join(amino_acids[line[17:20]] for line in atoms)
    coordinates = np.array([[float(line[30:38]), float(line[38:46]), float(line[46:54])] for line in atoms])
    return sequence, coordinates


def tm_align(query, reference):
    import tmtools

    query_sequence, query_xyz = ca_coordinates(query)
    ref_sequence, ref_xyz = ca_coordinates(reference)
    result = tmtools.tm_align(query_xyz, ref_xyz, query_sequence, ref_sequence)
    if result.seqxA.replace("-", "") != query_sequence or result.seqyA.replace("-", "") != ref_sequence:
        raise ValueError("TM-align returned an inconsistent sequence alignment")
    if not np.isfinite(result.rmsd):
        raise ValueError("Non-finite aligned RMSD")
    return dict(tm_generated=float(result.tm_norm_chain1), rmsd_A=float(result.rmsd))


def select_candidates(rows, top_k=10):
    groups = defaultdict(list)
    for row in rows:
        if is_valid(row) and row.get("TM_score") is not None and row.get("pLDDT") is not None:
            groups[row["reaction_id"]].append(dict(row, joint_score=(row["pLDDT"] / 100 + row["TM_score"]) / 2))
    selected = []
    for group in groups.values():
        order = sorted(group, key=lambda row: (-row["joint_score"], -row["TM_score"], -row["pLDDT"], row["attempt"]))
        seen = set()
        for row in order:
            if row["sequence"] in seen:
                continue
            seen.add(row["sequence"])
            selected.append(dict(row, rank=len(seen)))
            if len(seen) == top_k:
                break
    return selected


def ca_rmsd(moving, reference):
    """Kabsch RMSD for corresponding C-alpha coordinates, in angstroms."""
    moving, reference = np.asarray(moving), np.asarray(reference)
    x, y = moving - moving.mean(0), reference - reference.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    return float(np.sqrt(np.mean(np.sum((x @ u @ correction @ vt - y) ** 2, axis=1))))


def contact_occupancy(distances, cutoff_angstrom):
    """Fraction of trajectory frames in contact, using precomputed minimum heavy-atom distances."""
    return np.mean(np.asarray(distances) <= cutoff_angstrom, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--esmfold", required=True, help="ESMFold model ID or weights directory")
    parser.add_argument("--references", type=Path, help="JSONL with reaction_id and pdb path")
    parser.add_argument("--selected", type=Path, help="Write structural top-10 candidates")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.selected and not args.references:
        parser.error("--selected requires --references")
    rows = read_jsonl(args.attempts)
    refs = defaultdict(list)
    if args.references:
        for row in read_jsonl(args.references):
            path = Path(row["pdb"])
            refs[row["reaction_id"]].append(path if path.is_absolute() else args.references.parent / path)
    args.structures.mkdir(parents=True, exist_ok=True)
    fold = ESMFold(args.esmfold, args.device) if any(is_valid(row) for row in rows) else None
    cache = {}
    comparisons = {}
    for row in rows:
        if not is_valid(row):
            continue
        sequence = row["sequence"]
        if sequence not in cache:
            plddt, pdb = fold(sequence)
            path = args.structures / (hashlib.sha256(sequence.encode()).hexdigest() + ".pdb")
            path.write_text(pdb, encoding="ascii")
            cache[sequence] = (plddt, path)
        plddt, path = cache[sequence]
        row.update(pLDDT=plddt, pdb=str(path))
        rid = row["reaction_id"]
        if args.references and not refs[rid]:
            raise ValueError(f"Missing same-reaction reference structures for {rid}")
        if refs[rid]:
            key = (sequence, rid)
            if key not in comparisons:
                comparisons[key] = [tm_align(path, reference) for reference in refs[rid]]
            values = comparisons[key]
            row.update(
                TM_score=max(value["tm_generated"] for value in values),
                rmsd_A=mean([value["rmsd_A"] for value in values]),
            )
    write_jsonl(args.output, rows)
    selected = select_candidates(rows)
    if args.selected:
        write_jsonl(args.selected, selected)
    print(
        json.dumps(
            dict(pLDDT=reaction_macro(rows, "pLDDT"), selected=len(selected), rmsd_A=reaction_macro(selected, "rmsd_A"))
        )
    )


if __name__ == "__main__":
    main()
