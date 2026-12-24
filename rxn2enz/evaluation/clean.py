"""CLEAN hierarchical EC matching and exact EC4 reaction hits."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from ..data import read_jsonl, write_jsonl
from .sequence import is_valid, reaction_macro

EC = re.compile(r"[1-7]\.\d+\.\d+\.(?:\d+|n\d+)\Z")


def prefix_depth(predicted, target):
    depth = 0
    for p, t in zip(predicted.split("."), target.split(".")):
        if p != t or p in {"-", ""} or t in {"-", ""}:
            break
        depth += 1
    return min(depth, 4)


def hierarchy_score(predicted, targets):
    return max((prefix_depth(p, t) for p in predicted for t in targets), default=0)


def parse_predictions(path):
    predictions = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            if row[0] in predictions:
                raise ValueError(f"Duplicate CLEAN sequence ID: {row[0]}")
            values = {value.strip().split("/")[0].removeprefix("EC:") for value in row[1:] if value.strip()}
            if any(not EC.fullmatch(value) for value in values):
                raise ValueError("Invalid CLEAN prediction label")
            predictions[row[0]] = values
    return predictions


def load_vocabulary(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        text = stream.read()
    if "EC number" in text.splitlines()[0]:
        values = [row["EC number"] for row in csv.DictReader(text.splitlines(), delimiter="\t")]
    else:
        values = text.splitlines()
    vocabulary = {label.strip() for value in values for label in value.split(";") if label.strip()}
    if not vocabulary or any(not EC.fullmatch(value) for value in vocabulary):
        raise ValueError("Invalid CLEAN vocabulary")
    return vocabulary


def sequence_id(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def predict_clean(sequences, app, python=sys.executable, tokens_per_batch=4096):
    sequences = list(dict.fromkeys(sequences))
    if not sequences:
        return {}
    original = Path(app).resolve()
    with tempfile.TemporaryDirectory(prefix="rxn2enz-clean-") as directory:
        app = Path(directory)
        (app / "data").mkdir()
        for name in ("src", "esm", "data/pretrained", "data/split100.csv"):
            source, destination = original / name, app / name
            if not source.exists():
                raise FileNotFoundError(source)
            try:
                destination.symlink_to(source, target_is_directory=source.is_dir())
            except OSError:
                if source.is_dir():
                    shutil.copytree(source, destination)
                else:
                    shutil.copy2(source, destination)
        return _predict_clean(sequences, app, python, tokens_per_batch)


def _predict_clean(sequences, app, python, tokens_per_batch):
    namespace = "rxn2enz_" + uuid.uuid4().hex
    name = "inputs/" + namespace
    ids = {namespace + "_" + sequence_id(sequence): sequence for sequence in sequences}
    fasta = app / "data" / (name + ".fasta")
    fasta.parent.mkdir(parents=True, exist_ok=True)
    (app / "data/esm_data").mkdir(exist_ok=True)
    (app / "results/inputs").mkdir(parents=True, exist_ok=True)
    fasta.write_text("".join(f">{key}\n{seq}\n" for key, seq in ids.items()), encoding="ascii")
    with (app / "data" / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["Entry", "EC number", "Sequence"])
        writer.writerows((key, "0.0.0.0", seq) for key, seq in ids.items())
    subprocess.run(
        [
            python,
            str(app / "esm/scripts/extract.py"),
            "esm1b_t33_650M_UR50S",
            str(fasta),
            str(app / "data/esm_data"),
            "--include",
            "mean",
            "--truncation_seq_length",
            "1022",
            "--toks_per_batch",
            str(tokens_per_batch),
        ],
        cwd=app,
        check=True,
    )
    subprocess.run(
        [
            python,
            "-c",
            "import sys; sys.path.insert(0, 'src'); from CLEAN.infer import infer_maxsep; "
            "infer_maxsep('split100', sys.argv[1], report_metrics=False, pretrained=True, gmm=None)",
            name,
        ],
        cwd=app,
        check=True,
    )
    predictions = parse_predictions(app / "results" / (name + "_maxsep.csv"))
    if set(predictions) != set(ids):
        raise ValueError("CLEAN output does not cover exactly the submitted sequences")
    return {sequence_id(ids[key]): values for key, values in predictions.items()}


def score_rows(rows, reactions, predictions, vocabulary, training_sequences=None):
    expected = {sequence_id(row["sequence"]) for row in rows if is_valid(row)}
    if not expected <= set(predictions):
        raise ValueError("Missing CLEAN predictions for valid sequences")
    if any(not values <= vocabulary for values in predictions.values()):
        raise ValueError("CLEAN predictions outside supplied vocabulary")
    for row in rows:
        if not is_valid(row):
            continue
        targets = set(reactions[row["reaction_id"]]["target_ecs"])
        if not targets or any(not EC.fullmatch(target) for target in targets):
            raise ValueError("Expected complete target EC numbers")
        labels = predictions[sequence_id(row["sequence"])]
        depth = hierarchy_score(labels, targets)
        row.update(
            clean_predicted_ecs=sorted(labels),
            clean_score=depth,
            clean_ec4_hit=depth == 4,
            clean_ec4_supported=bool(targets & vocabulary),
        )
        if training_sequences is not None:
            row["exact_train_copy"] = row["sequence"] in training_sequences
    return rows


def summarize(rows, reactions, vocabulary):
    valid = [row for row in rows if is_valid(row)]
    result = dict(
        reactions=len(reactions),
        valid=len(valid),
        clean_score=reaction_macro(valid, "clean_score"),
        ec4_supported_reactions=sum(bool(set(row["target_ecs"]) & vocabulary) for row in reactions.values()),
        ec4_hit_reactions=len({row["reaction_id"] for row in valid if row["clean_ec4_hit"]}),
    )
    if all("exact_train_copy" in row for row in valid) and valid:
        novel = [row for row in valid if not row["exact_train_copy"]]
        result.update(
            noncopy_sequences=len(novel),
            noncopy_ec4_hit_reactions=len({row["reaction_id"] for row in novel if row["clean_ec4_hit"]}),
        )
    if valid and all("exact_full_train_copy" in row for row in valid):
        novel = [row for row in valid if not row["exact_full_train_copy"]]
        result.update(
            full_pool_noncopy_sequences=len(novel),
            full_pool_noncopy_ec4_hit_reactions=len({row["reaction_id"] for row in novel if row["clean_ec4_hit"]}),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--reactions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--clean-app", type=Path)
    source.add_argument("--predictions", type=Path, help="CLEAN maxsep CSV keyed by sequence SHA-256")
    parser.add_argument("--vocabulary", type=Path)
    parser.add_argument("--python", default=sys.executable, help="Python executable for the CLEAN environment")
    parser.add_argument("--training-fasta", type=Path, help="Sequences used in pretraining and paired training")
    parser.add_argument("--full-training-fasta", type=Path, help="All sequences in the training-pair pool")
    args = parser.parse_args()
    rows = read_jsonl(args.attempts)
    reactions = {row["reaction_id"]: row for row in read_jsonl(args.reactions)}
    if not args.clean_app and not args.vocabulary:
        parser.error("--predictions requires --vocabulary")
    vocabulary = load_vocabulary(args.vocabulary or args.clean_app / "data/split100.csv")
    sequences = {row["sequence"] for row in rows if is_valid(row)}
    predictions = (
        predict_clean(sequences, args.clean_app, args.python) if args.clean_app else parse_predictions(args.predictions)
    )
    training = None
    if args.training_fasta:
        from Bio import SeqIO

        training = {
            str(record.seq) for record in SeqIO.parse(args.training_fasta, "fasta") if str(record.seq) in sequences
        }
    score_rows(rows, reactions, predictions, vocabulary, training)
    if args.full_training_fasta:
        from Bio import SeqIO

        full = {
            str(record.seq) for record in SeqIO.parse(args.full_training_fasta, "fasta") if str(record.seq) in sequences
        }
        for row in rows:
            if is_valid(row):
                row["exact_full_train_copy"] = row["sequence"] in full
    write_jsonl(args.output, rows)
    print(json.dumps(summarize(rows, reactions, vocabulary), allow_nan=False))


if __name__ == "__main__":
    main()
