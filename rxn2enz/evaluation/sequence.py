"""Validity, exact masked pseudo-perplexity and sequence identity."""

import argparse
import json
import math
import statistics
import subprocess
import tempfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch
from Bio import Align, SeqIO
from Bio.Align import substitution_matrices

from ..data import read_jsonl, valid_sequence, write_jsonl


def is_valid(row):
    return bool(row.get("usable_sequence", row.get("eos", True))) and valid_sequence(row["sequence"])


def mean(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def reaction_macro(rows, metric):
    groups = defaultdict(list)
    for row in rows:
        groups[row["reaction_id"]].append(row.get(metric))
    return mean([mean(group) for group in groups.values()])


def pppl_score(model, input_ids, positions, mask_id, batch_size):
    """Exact leave-one-out PPPL; each batch row masks exactly one residue."""
    if not positions or batch_size < 1:
        raise ValueError("No residues or invalid mask batch size")
    total = 0.0
    with torch.inference_mode():
        for start in range(0, len(positions), batch_size):
            pos = torch.tensor(positions[start : start + batch_size], device=input_ids.device)
            masked = input_ids.expand(len(pos), -1).clone()
            indices = torch.arange(len(pos), device=input_ids.device)
            original = masked[indices, pos].clone()
            masked[indices, pos] = mask_id
            logits = model(input_ids=masked, attention_mask=torch.ones_like(masked)).logits
            logp = logits[indices, pos].float().log_softmax(-1)
            total -= float(logp[indices, original].sum())
    nll = total / len(positions)
    if not math.isfinite(nll):
        raise ValueError("Non-finite masked language model loss")
    return dict(mean_masked_nll=nll, pppl=math.exp(nll), n_residues=len(positions))


class PseudoPerplexity:
    def __init__(self, weights, device, batch_size=16):
        from transformers import AutoTokenizer, EsmForMaskedLM

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.tokenizer = AutoTokenizer.from_pretrained(weights)
        self.model = EsmForMaskedLM.from_pretrained(weights, torch_dtype=torch.float32).eval().to(device)
        self.device, self.batch_size = device, batch_size

    def __call__(self, sequence):
        tokens = self.tokenizer(sequence, return_tensors="pt", return_special_tokens_mask=True, truncation=False)
        positions = [i for i, value in enumerate(tokens["special_tokens_mask"][0]) if not value]
        if len(positions) != len(sequence):
            raise ValueError("Tokenizer does not cover every residue")
        batch = self.batch_size
        while True:
            try:
                return pppl_score(
                    self.model, tokens["input_ids"].to(self.device), positions, self.tokenizer.mask_token_id, batch
                )
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)


def make_aligner():
    aligner = Align.PairwiseAligner(mode="global")
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aligner.epsilon = 1e-6
    return aligner


def pairwise_identity(first, second, aligner=None):
    aligner = aligner if aligner is not None else make_aligner()
    a, b = aligner.align(first, second)[0]
    return 100.0 * sum(x == y for x, y in zip(a, b)) / len(a)


def diversity(rows):
    groups = defaultdict(list)
    for row in rows:
        if is_valid(row):
            groups[row["reaction_id"]].append(row["sequence"])
    aligner = make_aligner()
    result = {}
    for rid, sequences in groups.items():
        identities = [pairwise_identity(a, b, aligner) for a, b in combinations(sequences, 2)]
        result[rid] = dict(
            mean_identity_pct=mean(identities),
            median_identity_pct=statistics.median(identities) if identities else None,
            n_pairs=len(identities),
        )
    return result


def max_identity(sequences, training_fasta, executable="mmseqs", threads=4):
    """Maximum MMseqs2 identity with >=80% coverage of both sequences."""
    unique = list(dict.fromkeys(sequences))
    lookup = {sequence: i for i, sequence in enumerate(unique)}
    result = {sequence: dict(identity_pct=None, exact_train_copy=False) for sequence in unique}
    for record in SeqIO.parse(training_fasta, "fasta"):
        seq = str(record.seq)
        if seq in lookup:
            result[seq] = dict(identity_pct=100.0, exact_train_copy=True, nearest_id=record.id, qcov=1.0, tcov=1.0)
    queries = [sequence for sequence in unique if not result[sequence]["exact_train_copy"]]
    if not queries:
        return result
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        query, hits = root / "query.fasta", root / "hits.tsv"
        query.write_text("".join(f">{i}\n{seq}\n" for i, seq in enumerate(queries)), encoding="ascii")
        subprocess.run(
            [
                executable,
                "easy-search",
                str(query),
                str(training_fasta),
                str(hits),
                str(root / "tmp"),
                "--alignment-mode",
                "3",
                "-s",
                "7.5",
                "-e",
                "0.001",
                "--max-seqs",
                "10000",
                "-c",
                "0.8",
                "--cov-mode",
                "0",
                "--threads",
                str(threads),
                "-v",
                "1",
                "--format-output",
                "query,target,pident,qcov,tcov,alnlen",
            ],
            check=True,
        )
        for line in hits.read_text().splitlines():
            index, target, identity, qcov, tcov, length = line.split("\t")
            sequence = queries[int(index)]
            identity, qcov, tcov = float(identity), float(qcov), float(tcov)
            old = result[sequence]["identity_pct"]
            if min(qcov, tcov) >= 0.8 and (old is None or identity > old):
                result[sequence] = dict(
                    identity_pct=identity,
                    exact_train_copy=False,
                    nearest_id=target,
                    qcov=qcov,
                    tcov=tcov,
                    alignment_length=int(length),
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--esm2", help="ESM-2 model ID or weights directory")
    parser.add_argument("--training-fasta", type=Path)
    parser.add_argument("--mmseqs", default="mmseqs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    rows = read_jsonl(args.attempts)
    valid = [row for row in rows if is_valid(row)]
    for row in rows:
        row["validity"] = int(is_valid(row))
    sequences = list(dict.fromkeys(row["sequence"] for row in valid))
    if args.esm2 and sequences:
        scorer = PseudoPerplexity(args.esm2, args.device)
        scores = {sequence: scorer(sequence) for sequence in sequences}
        for row in valid:
            row.update(scores[row["sequence"]])
    if args.training_fasta:
        scores = max_identity(sequences, args.training_fasta, args.mmseqs, args.threads)
        for row in valid:
            row.update(scores[row["sequence"]])
    write_jsonl(args.output, rows)
    print(
        json.dumps(
            dict(
                attempts=len(rows),
                valid=len(valid),
                validity=reaction_macro(rows, "validity"),
                pppl=reaction_macro(valid, "pppl"),
                max_identity=reaction_macro(valid, "identity_pct"),
                identity_covered=sum(row.get("identity_pct") is not None for row in valid),
                diversity=diversity(rows),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
