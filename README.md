# Rxn2Enz

Rxn2Enz is a reaction-conditioned autoregressive enzyme sequence model. It combines global molecular representations and local reaction-center representations with residue-wise, head-specific gates in a protein decoder.

[![Rxn2Enz framework showing global and local reaction encoding, the gated protein decoder, and generation outcomes](figures/model.png)](figures/model.pdf)

## Installation

Use Python 3.10–3.12 and install PyTorch for your CPU or CUDA environment. From the repository root:

```sh
pip install -e .
```

Optional dependencies for evaluation, automatic atom mapping, and Parquet data are available through `pip install -e '.[evaluation,mapping,data]'`. MMseqs2, CLEAN and Horizyn-1 are installed separately when their corresponding metrics are needed. TM-align is provided by tmtools 0.2.0 in the evaluation extras. Use the official model checkpoints and software under their respective licenses. No third-party model implementation or model weights are bundled.

## Quick start

The following CPU smoke example uses a tiny randomly initialized model and synthetic sequence records to demonstrate the complete software interface. It requires only the core Python dependencies.

```sh
rxn2enz-prepare --reactions examples/reactions.jsonl --output work/graphs.pt
rxn2enz-train --config configs/smoke.yaml --stage pretrain --pairs examples/pairs.jsonl --graphs work/graphs.pt --output work/pretrain --device cpu
rxn2enz-train --config configs/smoke.yaml --stage paired --pairs examples/pairs.jsonl --graphs work/graphs.pt --init work/pretrain/epoch1.pt --output work/paired --device cpu
rxn2enz-generate --checkpoint work/paired/epoch1.pt --reactions examples/reactions.jsonl --graphs work/graphs.pt --output work/attempts.jsonl --attempts 3 --max-aa 16 --device cpu
rxn2enz-sequence --attempts work/attempts.jsonl --output work/quality.jsonl
```

## Paper model

`configs/default.yaml` defines the final 32-layer, 512-dimensional decoder with 8 attention heads, a 384-dimensional six-layer graph encoder and 32 global memory slots. The two-stage training procedure uses one complete sequence pretraining pass, followed by 12 paired epochs. Paired training uses 1,048,576 draws per epoch, allocated proportionally to the square root of the number of available pairs per reaction and sampled with replacement. At the end of epoch 10, the learning rate stays at its terminal value and the first 32 amino-acid targets receive fivefold loss weight. EOS and later tokens retain weight 1.

The paper checkpoint is `epoch12.pt` with SHA-256 `d411b739eba6c69eaac228d9117f80a1bc65c7631df81b1cf7cbc7c0f187888f`. Supply the checkpoint as a local file. The code release does not contain the training data or trained checkpoint.

### Data preparation

Each reaction JSONL record has the following fields:

| Field | Meaning |
| --- | --- |
| `reaction_id` | Unique reaction identifier |
| `full_reaction_smiles` | Complete reaction, including all components |
| `principal_reaction_smiles` | Principal reaction view used by the generative model |
| `full_mapped_smiles` | Atom-mapped complete reaction |
| `target_ecs` | List of full target EC numbers |

`rxn2enz-prepare` derives a global graph from the principal view and projects the complete-reaction center onto the mapped local view. If a principal view is missing, supply a JSON mapping of compound SMILES to their Rhea name lists with `--compound-names` to apply the paper's auxiliary-component rules. If mapping is missing, use the optional `--map` flag to call RXNMapper. Reactions with a previously established unavailable local view can declare `local_available: false` and `local_unavailable_reason`.

Preprocessed paper-format graph artifacts (`metadata` and `graphs`) can also be used directly. Training pairs are JSONL rows of `reaction_id`, `sequence`, and optionally `sequence_id`, `split`, and `isolation_group`. For the release's Parquet tables, add `--proteins proteins.parquet` and `--isolation-groups reaction_groups.parquet` when using `--pairs pairs.parquet`.

Use the frozen reaction-pair split for the paper comparisons. Exclude every pair belonging to a held-out reaction or its generation-input equivalence group during paired training. Passing the held-out panel records via `--heldout` verifies their reaction IDs and isolation groups against training records. Separate seen, unseen, validation-seen and validation-unseen panels remain distinct. Shared protein sequences may occur in different reaction pairs; exact copies are reported in evaluation.

### Train and generate

To train with two GPUs on Linux, set GPU visibility for your environment and use the same command on a single GPU by replacing `torchrun --standalone --nproc_per_node=2 -m rxn2enz.train` with `rxn2enz-train`:

```sh
torchrun --standalone --nproc_per_node=2 -m rxn2enz.train --config configs/default.yaml --stage pretrain --pairs train.jsonl --graphs graphs.pt --heldout heldout.jsonl --output work/pretrain
torchrun --standalone --nproc_per_node=2 -m rxn2enz.train --config configs/default.yaml --stage paired --pairs train.jsonl --graphs graphs.pt --heldout heldout.jsonl --init work/pretrain/epoch1.pt --output work/paired
```

Use `--resume` for an epoch-boundary checkpoint to restore the optimizer, step and per-process RNG state. For paper ablations, initialize paired training from the same pretraining checkpoint and set `--variant global_only`, `--variant local_only`, or `--variant fixed_gate`. The final option fixes each attention-head gate to 0.1. The full model is the default.

```sh
rxn2enz-generate --checkpoint epoch12.pt --reactions seen30.jsonl --graphs graphs.pt --output work/seen30.jsonl --panel-index 0
rxn2enz-generate --checkpoint epoch12.pt --reactions unseen30.jsonl --graphs graphs.pt --output work/unseen30.jsonl --panel-index 1
```

Generation defaults to 30 attempts per reaction, seed 42, temperature 0.8, top-p 0.95 and a 1,020-residue limit. Invalid attempts and duplicates are retained in the output. Panel record order is part of the seed definition.

## Evaluation

Each command accepts the JSONL generation output and writes per-attempt results. Use the same frozen panel, candidate bank and reference structures across methods. For comparisons of raw sequences, evaluate all valid attempts including duplicates. Macro averages weight each reaction equally.

### Sequence quality, novelty and diversity

```sh
rxn2enz-sequence --attempts work/seen30.jsonl --esm2 ESM2_WEIGHTS --training-fasta training.fasta --mmseqs mmseqs --output work/sequence.jsonl
```

Validity uses all attempts. Exact residue-wise masked PPPL uses ESM-2; MMseqs2 searches for the maximum training identity with at least 80% bidirectional coverage and records exact sequence copies. Within-reaction sequence diversity uses global BLOSUM62 pairwise alignment with gap-open −10 and gap-extension −0.5. `--esm2` and `--training-fasta` are optional if only validity and diversity are needed.

### Structural confidence and screening

```sh
rxn2enz-structure --attempts work/sequence.jsonl --esmfold ESMFOLD_WEIGHTS --structures work/structures --references refs.jsonl --output work/structure.jsonl --selected work/top10.jsonl
```

`refs.jsonl` contains `reaction_id` and `pdb` for every frozen same-reaction reference structure. ESMFold uses four recycles and the atom-weighted pLDDT. TM-align reports TM-score normalized by the generated sequence and Cα RMSD. Selection uses `(pLDDT/100 + max(TM-score))/2`, with ties ordered by TM-score, pLDDT and original attempt. Up to ten distinct sequences per reaction are retained. The RMSD is averaged across the references, then within reactions.

### Enzyme classification

```sh
rxn2enz-clean --attempts work/top10.jsonl --reactions seen30.jsonl --clean-app CLEAN_APP --training-fasta consumed_training.fasta --output work/clean.jsonl
```

The adapter uses the official CLEAN split100 max-separation inference. Alternatively, use `--predictions predictions.csv --vocabulary vocabulary.txt` for an existing CLEAN prediction table keyed by sequence SHA-256. Reports include EC prefix scores from 0 to 4, EC4 vocabulary coverage, exact EC4 reaction hits and hits after removing exact copies if the consumed-training sequence FASTA is supplied. Use `--full-training-fasta` to additionally report the full-pool copy filter. The final paper model's complete sequence pretraining pass covered all unique sequences in its training-pair pool.

### Reaction matching

```sh
rxn2enz-horizyn --attempts work/clean.jsonl --reactions seen30.jsonl --bank enzyme_bank.jsonl --checkpoint HORIZYN1_CHECKPOINT --config HORIZYN1_CONFIG --prott5 PROTT5_WEIGHTS --output work/horizyn.jsonl
```

Install the official [Horizyn package](https://github.com/dayhofflabs/horizyn) at commit `6944198303f2f0946d448a259ab788589cfd27b3` into the evaluation environment. Supply its Horizyn-1 development checkpoint and SOTA config. The fixed candidate-bank JSONL contains `reaction_id` and `sequence` rows. Full-reaction RDKit+/DRFP fingerprints and residue-mean ProtT5 embeddings are projected through Horizyn-1. A candidate's own identical bank entry is excluded and ties use mid-rank. To evaluate alternate product conditions, add `alternative_reaction_id` to a reaction record. The module also exposes full-reaction DRFP nearest-training chemical distance. The structure module exposes Kabsch Cα RMSD and trajectory contact-occupancy calculations for case studies.

## License

The Rxn2Enz source code is provided under the MIT license. The external evaluation models, pretrained weights and datasets have their own terms.
