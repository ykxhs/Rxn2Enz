"""Deterministic nucleus sampling from the Rxn2Enz decoder."""

import torch

from .decoder import AA, BOS, EOS


@torch.no_grad()
def generate(model, memory, seeds, max_aa=1020, top_p=0.95, temperature=1.0):
    if not seeds or max_aa < 1 or max_aa >= model.config.max_positions or not 0 < top_p <= 1 or temperature <= 0:
        raise ValueError("Invalid generation settings")
    model.eval()
    device = next(model.parameters()).device
    # Independent random streams keep sampling invariant to batch size.
    uniforms = torch.stack([torch.rand(max_aa + 1, generator=torch.Generator().manual_seed(s)) for s in seeds]).to(
        device
    )
    tokens = torch.full((len(seeds), 1), BOS, device=device, dtype=torch.long)
    cache = None
    projected = model.projected_memory(memory)
    finished = torch.zeros(len(seeds), device=device, dtype=torch.bool)
    sampled = []
    eos_at = torch.full((len(seeds),), -1, device=device, dtype=torch.long)
    for t in range(max_aa + 1):
        logits, cache = model(tokens, memory, cache, True, projected)
        probability = torch.softmax(logits[:, -1].float() / temperature, -1)
        sorted_p, order = probability.sort(descending=True)
        keep = sorted_p.cumsum(-1) - sorted_p < top_p
        filtered = torch.zeros_like(probability).scatter(1, order, sorted_p * keep)
        filtered /= filtered.sum(-1, keepdim=True)
        next_token = (uniforms[:, t, None] >= filtered.cumsum(-1)).sum(-1).clamp(max=EOS)
        newly = ~finished & (next_token == EOS)
        eos_at[newly] = t
        finished |= newly
        sampled.append(next_token)
        tokens = next_token[:, None]
        if bool(finished.all()):
            break
    matrix = torch.stack(sampled, 1).cpu().tolist()
    ends = eos_at.cpu().tolist()
    return [
        dict(sequence="".join(AA[v] for v in row[: end if end >= 0 else max_aa] if v < 20), eos=end >= 0, seed=seed)
        for row, end, seed in zip(matrix, ends, seeds)
    ]


def attempt_seed(seed, panel_index, reaction_index, attempt):
    if attempt <= 20:
        return seed * 1_000_000 + 100_000 * panel_index + 20 * reaction_index + attempt - 1
    return seed * 10_000_000 + 100_000 * panel_index + 1000 * reaction_index + attempt - 1


def main():
    import argparse
    import hashlib
    from pathlib import Path

    from .data import (
        GraphStore,
        build_artifact,
        file_sha256,
        read_jsonl,
        valid_sequence,
        write_jsonl,
    )
    from .model import load_checkpoint
    from .reaction_graph import vocabulary_metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reactions", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, help="Optional preprocessed reaction graph artifact")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempts", type=int, default=30)
    parser.add_argument("--max-aa", type=int, default=1020)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--panel-index", type=int, default=0, help="Nonnegative panel index used to derive sampling seeds"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not 1 <= args.attempts <= 100 or args.panel_index < 0:
        parser.error("attempts must be in 1..100 and panel-index nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda":
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    model, vocab = load_checkpoint(args.checkpoint, device)
    model.eval()
    records = read_jsonl(args.reactions)
    store = GraphStore.load(args.graphs) if args.graphs else GraphStore(build_artifact(records))
    if any(vocab.get(key) != store.vocab.get(key) for key in vocabulary_metadata()):
        raise ValueError("Checkpoint graph vocabulary mismatch")
    checkpoint_sha = file_sha256(args.checkpoint)
    results = []
    for i, row in enumerate(records):
        rid = row["reaction_id"]
        for first in range(1, args.attempts + 1, 20):
            attempts = list(range(first, min(first + 20, args.attempts + 1)))
            seeds = [attempt_seed(args.seed, args.panel_index, i, attempt) for attempt in attempts]
            with (
                torch.inference_mode(),
                torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
            ):
                memory = model.memory_encoder(store.batch([rid] * len(attempts), device))
                events = generate(model, memory, seeds, args.max_aa, args.top_p, args.temperature)
            for attempt, event in zip(attempts, events):
                sequence = event["sequence"]
                results.append(
                    dict(
                        event,
                        reaction_id=rid,
                        attempt=attempt,
                        sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
                        usable_sequence=event["eos"] and valid_sequence(sequence, args.max_aa),
                        checkpoint_sha256=checkpoint_sha,
                    )
                )
    write_jsonl(args.output, results)


if __name__ == "__main__":
    main()
