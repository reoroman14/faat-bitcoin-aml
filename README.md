# FAAT for Bitcoin AML: feasible laundering attacks and feasibility-aware adversarial training

Code for the paper:

> A. Aburomman and D. Al-Heyari, "Evasion-Robust Illicit Account Detection in Bitcoin: Feasible Laundering Attacks on Social Graph Neural Networks and Feasibility-Aware Adversarial Training" (under review).

The repository contains:

- a causal address-feature builder for Elliptic++ (features use only activity up to the current time step);
- a problem-space attack in which a launderer changes only its own transactions (operations A1 to A6: fresh address, output split, hop, decoy self-transactions, fee, timing), with a feasibility checker (11 conditions), real median fees and budgets (K, B);
- greedy, beam and random-restart query attacks, transfer attacks and an unconstrained feature-space upper bound;
- feasibility-aware adversarial training (FAAT) and the robust stacked ensemble (RSE) built on SGNN, cost-sensitive XGBoost and a transaction-level XGBoost view;
- the evaluation at equal false-positive rates, seeds, GraphSAGE baseline and bootstrap intervals.

## Layout

| Folder | Contents |
|---|---|
| `src/features` | causal address features (55) and the raw transaction edge index |
| `src/attack` | attack state, operations A1 to A6, feasibility checker, fee market, local feature rebuild, greedy search, replay |
| `src/attack2` | label-blind donors (D1, D2), rebuild and search used from task 6 on, SGNN graph rebuild and rescoring |
| `src/rse` | RSE views (V1 frozen SGNN, V2 cost-sensitive XGBoost, V3 transaction XGBoost), meta-learner, fast SGNN scorer |
| `src/robust` | FAAT augmentation, score-minimising search, beam and random-restart strategies |
| `src/final` | GraphSAGE baseline and shared evaluation code |
| `tools/task02` to `tools/task09` | the scripts run for each experiment stage (see below) |
| `sgnn_patches` | our changes to the SGNN code, as patches (see below) |
| `results` | summary CSV files of every stage and the data behind the figures |
| `figures` | `make_figures.py` rebuilds the four data figures of the paper from `results/` |

## Experiment stages

| Stage | What it does | Paper |
|---|---|---|
| task02 to task03 | reproduce SGNN on the released split (P1); tree baselines | Table on protocols |
| task04 | temporal protocol P2 (train steps 1 to 30, validation 31 to 34, test 35 to 49) with causal features; per-step F1 | RQ1, Fig. 2 |
| task05 | feasible attacks on the tree models, unconstrained upper bound, replay check | RQ2 |
| task06 | label-blind donors, transfer to SGNN, direct SGNN attack | RQ2, Fig. 3 |
| task07 | RSE, FAAT rounds, clean, transfer and direct evaluation, ablation | RQ3 |
| task08 | score-minimising attacks S1 to S3, equal-FPR comparison, augmentation weights, operation usage | RQ3, Figs. 4 and 5 |
| task09 | GraphSAGE, extra seeds, row and cluster bootstrap | RQ3, robustness checks |

The `_*.sh` files in each task folder are the exact launch commands used.

## Data

Elliptic++ is available from https://github.com/git-disl/EllipticPlusPlus. The data are not included here.

## SGNN baseline

SGNN is the code of Song et al. (IEEE TIFS 2025), https://github.com/CloudLab-NEU/SGNN, used at commit `45cedaf451f68b6552a316d33d92fd1e979b7c40`. The SGNN code has no licence file, so it is not copied into this repository. To rebuild our SGNN setup:

```
git clone https://github.com/CloudLab-NEU/SGNN baseline/SGNN_causal
cd baseline/SGNN_causal
git checkout 45cedaf451f68b6552a316d33d92fd1e979b7c40
git apply ../../sgnn_patches/*.patch
cp ../../sgnn_patches/protocol.py dataloader/protocol.py
```

The patches add the temporal protocol P2, validation-based epoch selection, causal address features and the data paths. The attack scripts use a second copy with the same patches, `baseline/SGNN_attack`.

## Environment

Python 3.12, PyTorch 2.2.0 with CUDA 11.8, PyTorch Geometric 2.5.3, scikit-learn 1.3.1, XGBoost 3.4.1. See `requirements.txt`.

```
pip install -r requirements.txt
```

## Paths

The scripts were run with the project root at `D:\BitcoinAML_SGNN` (Windows) and use that root in their path constants. To run elsewhere, either place the repository at that path or replace `D:\BitcoinAML_SGNN` in the scripts with your own root.

## Figures

```
python figures/make_figures.py
```

## Licence

MIT, see `LICENSE`. This covers the code in this repository only, not SGNN or Elliptic++.

## Contact

Abdulla Aburomman, Applied Science Private University, Amman, Jordan: a_aburomman@asu.edu.jo
