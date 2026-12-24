"""Sequence pretraining and reaction-paired Rxn2Enz training."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import math
import hashlib
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
import yaml

from .data import GraphStore, batches, pair_groups, paired_draws, read_jsonl, read_pairs, valid_sequence
from .decoder import Config, sequence_batch
from .model import Model


def conditional_parameter(name):
    return name.startswith("memory_encoder.") or any(part in name for part in
        (".global_attn.", ".local_attn.", ".condition_norm.", ".gate_net."))


def optimizer(model, stage):
    groups = {}
    for name, parameter in model.named_parameters():
        conditional = conditional_parameter(name)
        parameter.requires_grad_(stage == "paired" or not conditional)
        if not parameter.requires_grad:
            continue
        peak = 2e-4 if stage == "pretrain" else 3e-5 if ".gate_net." in name else 3e-4 if conditional else 5e-5
        decay = .1 if parameter.ndim >= 2 and ".gate_net." not in name else 0.
        groups.setdefault((peak, decay), []).append(parameter)
    return torch.optim.AdamW([dict(params=params, lr=peak * .1, peak=peak, weight_decay=decay)
                              for (peak, decay), params in groups.items()], betas=(.9, .95),
                            fused=next(model.parameters()).is_cuda)


def rate(step, total, warmup=1000):
    if step <= warmup:
        return .1 + .9 * (step - 1) / max(1, warmup - 1)
    if step >= total:
        return .1
    return .1 + .45 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))


def prefix_objective(logits, target, prefix_length=32, prefix_weight=1.):
    raw = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), reduction="none").view_as(target)
    valid = target != -100
    positions = torch.arange(target.shape[1], device=target.device)[None, :]
    prefix = (positions < prefix_length) & (target >= 0) & (target < 20)
    weights = valid.float() + (prefix_weight - 1) * prefix.float()
    return ((raw * weights).sum(1) / weights.sum(1)).mean()


class TrainingModule(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, y, graph, prefix_length, prefix_weight):
        memory = None if graph is None else self.model.memory_encoder(graph)
        logits, _ = self.model(x, memory)
        return prefix_objective(logits, y, prefix_length, prefix_weight)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args):
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    c = Config(**settings["model"])
    options = settings["training"]
    seed = int(settings["seed"])
    stage = args.stage
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(args.device if args.device else (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    seed_everything(seed)
    store = GraphStore.load(args.graphs)
    pairs = read_pairs(args.pairs, args.proteins, args.isolation_groups)
    if args.heldout:
        heldout = [row for path in args.heldout for row in read_jsonl(path)]
        blocked_ids = {row["reaction_id"] for row in heldout}
        blocked_groups = {row["isolation_group"] for row in heldout if "isolation_group" in row}
        if blocked_groups and any("isolation_group" not in row for row in pairs):
            raise ValueError("Training rows must carry isolation_group when held-out groups are provided")
        if any(row["reaction_id"] in blocked_ids or row.get("isolation_group") in blocked_groups for row in pairs):
            raise ValueError("Training pairs intersect held-out reactions or isolation groups")
    min_aa = options.get("min_aa", 50)
    max_aa = min(options.get("max_aa", 1020), c.max_positions - 1)
    if not pairs or any(not valid_sequence(row["sequence"], max_aa) or len(row["sequence"]) < min_aa for row in pairs):
        raise ValueError("Training input contains missing or invalid sequences; prepare eligible pairs first")
    if any(row["reaction_id"] not in store.graphs for row in pairs):
        raise ValueError("Training pair has no reaction graph")
    def sequence_key(row):
        return row.get("sequence_id") or "SEQ_" + hashlib.sha256(row["sequence"].encode()).hexdigest()[:20]
    pairs.sort(key=lambda row: (row["reaction_id"], sequence_key(row)))
    if stage == "pretrain":
        sequences = sorted({row["sequence"] for row in pairs}, key=lambda sequence: hashlib.sha256(sequence.encode()).hexdigest())
    else:
        sequences = [row["sequence"] for row in pairs]
    lengths = np.array([len(sequence) for sequence in sequences])
    groups = pair_groups(pairs) if stage == "paired" else None
    batch_size = options[f"{stage}_batch_size"]
    epochs = options[f"{stage}_epochs"] if args.epochs is None else args.epochs
    draws = len(sequences) if stage == "pretrain" else options["paired_draws"]
    if min(batch_size, epochs, draws, options[f"{stage}_microbatch"]) < 1:
        raise ValueError("Epochs, draw count and batch sizes must be positive")
    steps_per_epoch = math.ceil(draws / batch_size)
    schedule_steps = steps_per_epoch * (options["prefix_start_epoch"] if stage == "paired" else options.get("pretrain_schedule_epochs", epochs))

    model = Model(c, store.vocab)
    state = torch.load(args.resume or args.init, map_location="cpu", weights_only=True) if (args.resume or args.init) else None
    variant = args.variant
    if state is not None:
        if state["config"] != asdict(c) or any(state["vocab"].get(key) != value for key, value in store.vocab.items() if key in state["vocab"]):
            raise ValueError("Checkpoint configuration or graph vocabulary mismatch")
        source_variant = state.get("variant", "full")
        model.set_variant(source_variant)
        model.load_state_dict(state["model"], strict=True)
        if source_variant != variant and source_variant != "full":
            raise ValueError("Cannot switch between ablated checkpoint variants")
        if source_variant == "full" and variant != "full":
            model.set_variant(variant)
    else:
        model.set_variant(variant)
    model.to(device)
    model.activation_checkpointing = options.get("activation_checkpointing", True)
    opt = optimizer(model, stage)
    start_epoch = step = 0
    if args.resume:
        if state.get("stage") != stage or state.get("variant", "full") != variant or state.get("world_size") != world:
            raise ValueError("Resume requires the same training stage, variant and process count")
        start_epoch, step = state["epoch"], state["step"]
        if step != start_epoch * steps_per_epoch:
            raise ValueError("Resume requires an epoch-boundary checkpoint with the same batch plan")
        opt.load_state_dict(state["optimizer"])
        rng = state["rng"][rank]
        torch.set_rng_state(rng["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], device)
    del state
    module = TrainingModule(model)
    if world > 1:
        module = DistributedDataParallel(module, device_ids=[device.index] if device.type == "cuda" else None,
                                         broadcast_buffers=False, find_unused_parameters=stage == "paired")
    rng = np.random.default_rng(seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        chosen = np.arange(len(sequences)) if stage == "pretrain" else paired_draws(groups, draws, rng, seed)
        plan = batches(chosen, lengths, rng, batch_size)
        if epoch <= start_epoch:
            continue
        model.train()
        prefix_weight = options["prefix_weight"] if stage == "paired" and epoch > options["prefix_start_epoch"] else 1.
        for ids in plan:
            step += 1
            local = ids[rank::world]
            micro = options[f"{stage}_microbatch"]
            if stage == "paired":
                max_nodes = max(len(store.graphs[pairs[i]["reaction_id"]]["global_graph"]["node_cat"]) for i in ids)
                while micro * max_nodes > options.get("graph_node_budget", 24000) and micro > 1:
                    micro //= 2
            count = math.ceil(math.ceil(len(ids) / world) / micro)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.
            for j in range(count):
                selection = local[j * micro:(j + 1) * micro]
                sample = selection if len(selection) else ids[:1]
                x, y = sequence_batch([sequences[i] for i in sample], device)
                graph = store.batch([pairs[i]["reaction_id"] for i in sample], device) if stage == "paired" else None
                sync = module.no_sync() if world > 1 and j < count - 1 else nullcontext()
                with sync:
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        loss = module(x, y, graph, options["prefix_length"], prefix_weight)
                    (loss * (world * len(selection) / len(ids))).backward()
                loss_sum += float(loss.detach()) * len(selection)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            for group in opt.param_groups:
                group["lr"] = group["peak"] * rate(step, schedule_steps, options["warmup_steps"])
            opt.step()
            if rank == 0 and step % options.get("log_every", 100) == 0:
                print(f"{stage} epoch={epoch} step={step} loss={loss_sum / max(1, len(local)):.4f}", flush=True)
        own_rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        all_rng = [own_rng]
        if world > 1:
            all_rng = [None] * world
            dist.all_gather_object(all_rng, own_rng)
        if rank == 0:
            target = args.output / f"epoch{epoch}.pt"
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), config=asdict(c), vocab=store.vocab,
                            epoch=epoch, step=step, stage=stage, variant=variant, seed=seed, world_size=world,
                            rng=all_rng), target.with_suffix(".tmp"))
            target.with_suffix(".tmp").replace(target)
            print(f"Saved {target}", flush=True)
    if world > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=["pretrain", "paired"], required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--proteins", type=Path, help="Protein Parquet table, when --pairs is Parquet")
    parser.add_argument("--isolation-groups", type=Path, help="Reaction isolation-group Parquet table")
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, nargs="+", help="Held-out reaction and isolation-group JSONL files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device")
    parser.add_argument("--variant", choices=["full", "global_only", "local_only", "fixed_gate"], default="full")
    parent = parser.add_mutually_exclusive_group()
    parent.add_argument("--init", type=Path, help="Initialize from the preceding training stage")
    parent.add_argument("--resume", type=Path, help="Resume model, optimizer, and per-rank RNG state")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
