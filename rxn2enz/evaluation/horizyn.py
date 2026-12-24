"""Full-reaction matching with the official Horizyn-1 model and a fixed enzyme bank."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from ..data import file_sha256, read_jsonl, write_jsonl
from .sequence import is_valid, reaction_macro


def reciprocal_rank(score, other_scores, tolerance=1e-8):
    greater = sum(float(value) > score + tolerance for value in other_scores)
    tied = sum(abs(float(value) - score) <= tolerance for value in other_scores)
    rank = 1 + greater + tied / 2
    return dict(rank=rank, worst_rank=1 + greater + tied, mrr=1 / rank)


class HorizynScorer:
    def __init__(self, checkpoint, config, prott5, device):
        from horizyn.model import DualContrastiveModel
        from transformers import T5EncoderModel, T5Tokenizer

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        hp = state["hyper_parameters"]

        def dimensions(values):
            return dict(
                input_dim=values[0],
                output_dim=values[-1],
                num_layers=len(values) - 2,
                widths=values[1:-1],
                normalise_output=True,
            )

        self.model = DualContrastiveModel(
            query_encoder_kwargs=dimensions(hp["query_encoder_dims"]),
            target_encoder_kwargs=dimensions(hp["target_encoder_dims"]),
        )
        self.model.load_state_dict(
            {
                key.removeprefix("model."): value
                for key, value in state["state_dict"].items()
                if key.startswith("model.")
            },
            strict=True,
        )
        self.model.eval().to(device)
        self.tokenizer = T5Tokenizer.from_pretrained(prott5, do_lower_case=False)
        self.prott5 = T5EncoderModel.from_pretrained(prott5, torch_dtype=torch.float32).eval().to(device)
        self.device = device
        self.config = yaml.safe_load(Path(config).read_text(encoding="utf-8"))["data"]
        self.sequence_cache = {}
        self.reaction_cache = {}

    def reaction(self, full_reaction):
        if not full_reaction or len(full_reaction.split(">>")) != 2:
            raise ValueError("Missing complete reaction SMILES")
        if full_reaction in self.reaction_cache:
            return self.reaction_cache[full_reaction]
        from horizyn.datasets.base import BaseDataset
        from horizyn.datasets.fingerprints.drfp import DRFPFingerprintDataset
        from horizyn.datasets.fingerprints.rdkit_plus import RDKitPlusFingerprintDataset

        config = self.config
        dataset = BaseDataset(keys=["reaction"], array_data=[{"reaction_smiles": full_reaction}])
        standardization = dict(
            standardize=config.get("standardize_reactions", True),
            standardize_hypervalent=config.get("standardize_hypervalent", True),
            standardize_remove_hs=config.get("standardize_remove_hs", True),
            standardize_kekulize=config.get("standardize_kekulize", False),
            standardize_uncharge=config.get("standardize_uncharge", True),
            standardize_metals=config.get("standardize_metals", True),
        )
        rdkit = RDKitPlusFingerprintDataset(
            reaction_dataset=dataset,
            vec_dim=config.get("rdkit_fp_dim", 1024),
            mol_fp_type="morgan",
            rxn_fp_type="struct",
            use_chirality=True,
            **standardization,
        )
        drfp = DRFPFingerprintDataset(
            reaction_dataset=dataset, vec_dim=config.get("drfp_dim", 1024), radius=3, rings=True, **standardization
        )
        features = torch.cat([rdkit["reaction"], drfp["reaction"]], dim=0)
        with torch.inference_mode():
            vector = self.model.query_encoder(features.float()[None].to(self.device))[0].cpu().numpy()
        self.reaction_cache[full_reaction] = vector
        return vector

    def protein(self, sequence):
        if sequence not in self.sequence_cache:
            tokens = self.tokenizer(" ".join(sequence), return_tensors="pt", truncation=False)
            if (
                tokens["input_ids"].shape != (1, len(sequence) + 1)
                or (tokens["input_ids"] == self.tokenizer.unk_token_id).any()
            ):
                raise ValueError("ProtT5 tokenization failed")
            with torch.inference_mode():
                hidden = self.prott5(**{key: value.to(self.device) for key, value in tokens.items()}).last_hidden_state[
                    0
                ]
                feature = hidden[: len(sequence)].mean(0).float()
                vector = self.model.target_encoder(feature[None])[0].cpu().numpy()
            self.sequence_cache[sequence] = vector
        return self.sequence_cache[sequence]

    def score(self, sequence, full_reaction):
        return float(self.protein(sequence) @ self.reaction(full_reaction))


def chemical_distance(query, training_reactions):
    """One minus the maximum full-reaction DRFP Tanimoto similarity."""
    from drfp import DrfpEncoder

    def encode(reaction):
        if not reaction or len(reaction.split(">>")) != 2:
            raise ValueError("Missing complete reaction SMILES")
        value = np.asarray(DrfpEncoder.encode(reaction, n_folded_length=2048, radius=3)[0], dtype=bool)
        if not value.any():
            raise ValueError("Empty DRFP fingerprint")
        return value

    query = encode(query)
    maximum = max(
        (
            np.count_nonzero(query & train) / np.count_nonzero(query | train)
            for train in map(encode, training_reactions)
        ),
        default=None,
    )
    if maximum is None:
        raise ValueError("Training reaction collection is empty")
    return 1.0 - maximum


def score_rows(rows, reactions, bank, scorer):
    for row in rows:
        if not is_valid(row):
            continue
        rid, sequence = row["reaction_id"], row["sequence"]
        full = reactions[rid]["full_reaction_smiles"]
        if not bank.get(rid) or len(bank[rid]) != len(set(bank[rid])):
            raise ValueError(f"Missing or duplicated fixed candidate bank for {rid}")
        score = scorer.score(sequence, full)
        others = [scorer.score(candidate, full) for candidate in bank[rid] if candidate != sequence]
        ranks = reciprocal_rank(score, others)
        row.update(
            horizyn_score=score,
            reaction_view="full",
            mrr=ranks["mrr"],
            horizyn_rank=ranks["rank"],
            horizyn_worst_rank=ranks["worst_rank"],
            candidate_count=len(others) + 1,
            full_reaction_sha256=hashlib.sha256(full.encode()).hexdigest(),
            candidate_bank_sha256=hashlib.sha256(json.dumps(bank[rid], separators=(",", ":")).encode()).hexdigest(),
        )
        if "alternative_reaction_id" in reactions[rid]:
            alternative = reactions[reactions[rid]["alternative_reaction_id"]]["full_reaction_smiles"]
            row["alternative_score"] = scorer.score(sequence, alternative)
            row["target_minus_alternative"] = score - row["alternative_score"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--reactions", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True, help="Fixed bank JSONL rows with reaction_id and sequence")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Official Horizyn-1 checkpoint")
    parser.add_argument("--config", type=Path, required=True, help="Horizyn-1 configuration (YAML)")
    parser.add_argument("--prott5", required=True, help="ProtT5 weights path or model ID")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    rows = read_jsonl(args.attempts)
    reactions = {row["reaction_id"]: row for row in read_jsonl(args.reactions)}
    bank = defaultdict(list)
    for row in read_jsonl(args.bank):
        bank[row["reaction_id"]].append(row["sequence"])
    for row in reactions.values():
        if not row.get("full_reaction_smiles"):
            raise ValueError(f"Missing full reaction for {row['reaction_id']}")
    scorer = HorizynScorer(args.checkpoint, args.config, args.prott5, args.device)
    score_rows(rows, reactions, bank, scorer)
    checkpoint_sha256 = file_sha256(args.checkpoint)
    for row in rows:
        if is_valid(row):
            row["horizyn_checkpoint_sha256"] = checkpoint_sha256
    write_jsonl(args.output, rows)
    print(
        json.dumps(
            dict(
                mrr=reaction_macro(rows, "mrr"),
                target_score=reaction_macro(rows, "horizyn_score"),
                alternative_score=reaction_macro(rows, "alternative_score"),
            )
        )
    )


if __name__ == "__main__":
    main()
