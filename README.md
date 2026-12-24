# Rxn2Enz

Rxn2Enz generates enzyme sequences from chemical reactions. A shared graph encoder captures global molecular features and local changes at the reaction center. The decoder uses a separate gate for each attention head to combine these features as it predicts each amino acid.

[![Rxn2Enz architecture and generation results](figures/model.png)](figures/model.pdf)

## Installation

Use Python 3.10–3.12 and a PyTorch build compatible with your CPU or GPU. Install Rxn2Enz from the repository root.

```sh
pip install -e .
```

Optional extras include `evaluation` for scoring, `mapping` for atom mapping, and `data` for Parquet support.

## Usage

The [example reactions](examples/reactions.jsonl) and [reaction–sequence pairs](examples/pairs.jsonl) use JSON Lines. The `reaction_id` field links each sequence to its reaction.

Build reaction graphs from the example data. For reactions without atom mapping, install the `mapping` extra and add `--map`.

```sh
rxn2enz-prepare --reactions examples/reactions.jsonl --output graphs.pt
```

Use `rxn2enz-train` to pretrain on protein sequences (`--stage pretrain`) and then train on reaction–sequence pairs (`--stage paired`). Choose the [full model](configs/default.yaml) or the [small CPU example](configs/smoke.yaml).

Use `rxn2enz-generate` to sample sequences from a trained model. Adjust `--attempts`, `--temperature`, and `--top-p` to control sampling.

Run any command with `--help` to see its inputs and options.

## Evaluation

| Command | Metrics |
| --- | --- |
| `rxn2enz-sequence` | Sequence validity, diversity, ESM-2 pseudo-perplexity, and maximum identity to training sequences |
| `rxn2enz-structure` | ESMFold pLDDT, TM-score, and Cα RMSD |
| `rxn2enz-clean` | EC prefix agreement, EC4 coverage, and EC4 hits before and after excluding exact training copies |
| `rxn2enz-horizyn` | Horizyn-1 reaction matching scores, mean reciprocal rank, and target versus alternative reaction scores |

MMseqs2, CLEAN, and [Horizyn-1](https://github.com/dayhofflabs/horizyn) are separate dependencies for their respective metrics.

## License

Rxn2Enz is released under the [MIT License](LICENSE).
