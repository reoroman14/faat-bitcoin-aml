# FAAT for Bitcoin AML: feasible laundering attacks and feasibility-aware adversarial training

Code for the paper:

> "Feasibility-Aware Adversarial Training for Evasion-Robust Illicit Account Detection in Bitcoin" (under review).

The repository contains:

- a causal address-feature builder for Elliptic++ (features use only activity up to the current time step);
- a problem-space attack in which a launderer changes only its own transactions (operations A1 to A6: fresh address, output split, hop, decoy self-transactions, fee, timing), with a feasibility checker (11 conditions), real median fees and budgets (K, B);
- greedy, beam and random-restart query attacks, transfer attacks and an unconstrained feature-space upper bound;
- feasibility-aware adversarial training (FAAT) and the robust stacked ensemble (RSE) built on SGNN, cost-sensitive XGBoost and a transaction-level XGBoost view;
- the evaluation at equal false-positive rates, seeds, GraphSAGE baseline and bootstrap intervals;
- measurement of false alarms on licit addresses changed by the same feasible operations, balanced FAAT (licit augmentation) and the robustness versus false-alarm trade-off over the licit ratio.

## Layout

| Folder | Contents |
|---|---|
| `src/features` | causal address features (55) and the raw transaction edge index |
| `src/attack` | attack state, operations A1 to A6, feasibility checker, fee market, local feature rebuild, greedy search, replay |
| `src/attack2` | label-blind donors (D1, D2), rebuild and search used from task 6 on, SGNN graph rebuild and rescoring |
| `src/rse` | RSE views (V1 frozen SGNN, V2 cost-sensitive XGBoost, V3 transaction XGBoost), meta-learner, fast SGNN scorer |
| `src/robust` | FAAT augmentation, score-minimising search, beam and random-restart strategies |
| `src/final` | GraphSAGE baseline and shared evaluation code |
| `src/review` | decision-only attacker (S4), address-only models, feature-space training, GraphSAGE-FAAT, memory guard (task 10 on) |
| `tools/task02` to `tools/task21` | the scripts run for each experiment stage (see below) |
| `sgnn_patches` | our changes to the SGNN code, as patches (see below) |
| `results` | summary CSV files of every stage and the data behind the figures; `results/task14` and `results/task15` hold the result tables of tasks 14 and 15; `results/task19` to `results/task21` hold the summary files, paper-ready tables and replay checks of tasks 19 to 21 |
| `figures` | `make_figures.py` rebuilds Figures 2, 3, 6 and 7 of the paper (Figure 3 from values written in the script, the other three from `results/`) |

## Experiment stages

| Stage | What it does | Paper |
|---|---|---|
| task02 to task03 | reproduce SGNN on the released split (P1); tree baselines | Table 6 |
| task04 | temporal protocol P2 (train steps 1 to 30, validation 31 to 34, test 35 to 49) with causal features; per-step F1 | RQ1, Fig. 2 |
| task05 | feasible attacks on the tree models, unconstrained upper bound, replay check | RQ2 |
| task06 | label-blind donors, transfer to SGNN, direct SGNN attack | RQ2, Fig. 3 |
| task07 | RSE, FAAT rounds, clean, transfer and direct evaluation, ablation | RQ3 |
| task08 | score-minimising attacks S1 to S3, equal-FPR comparison, augmentation weights, operation usage | RQ3, Figs. 6 and 7 |
| task09 | GraphSAGE, extra seeds, row and cluster bootstrap | RQ3, robustness checks |

The `_*.sh` files in each task folder are the exact launch commands used.

## Tasks 10 to 15

| Stage | What it does | Paper |
|---|---|---|
| task10 | hyperparameter and seed records, decision-only attacker (S4), donor rules D0 to D2, new target samples, address-only models, GraphSAGE-FAAT, replay check | Appendix A (hyperparameters and seeds); Table 14 |
| task11 | stable and drift periods, compute cost, the worked attack example, attack costs, threshold sensitivity | Figures 4 and 5, Table 15 |
| task12 | attack cost against address value, a cleaner worked example, inference time | Figures 4 and 5, Table 15 |
| task13 | S1 and S2 on every flagged illicit test address (no sampling), wide beam and longer decision-only searches | Section 6.3.2, Table 10 |
| task14 | adaptive attacks on V2-FAAT: wider beam, defence-aware search, surrogate-guided search; replay check | Section 6.3.3, Table 11 |
| task15 | V2-FAAT-x: two further FAAT rounds on the wider grid of operation values, then second-generation attacks on it | Section 6.3.4, Table 12, Figure 10 |

Launch commands: task10 runs its jobs from the queue files (`*_queue*.txt`) through `_queue.sh` and `scheduler.py`; tasks 13 to 15 use the `.sh` files in their folders (for example `run_all.sh`, `pilot.sh`, `rounds.sh`); the task11 and task12 scripts are run directly with Python. The numbers behind Tables 10, 11, 12 and 14 are in `results/task_10_summary.csv`, `results/task_15_summary.csv`, `results/task13/`, `results/task14/` and `results/task15/`.

## Tasks 19 to 21

| Stage | What it does | Paper |
|---|---|---|
| task19 | second temporal split P3 (fit 1-20, validation 21-24, test 25-34); held-out donor rules D3, D4, D5; separability of imputed transactions; false alarms on changed licit test addresses | Robustness checks (P3 and donors); RQ4 |
| task20 | balanced FAAT (V2-FAAT-bal), licit augmentation at a 1:1 ratio, three seeds; false alarms, held-out changes, P3, adaptive attacks | RQ4 |
| task21 | FAAT with licit ratios 0.10, 0.25 and 0.50 (three seeds), ratio chosen on validation data only, trade-off curve, deployment what-if, P3 and adaptive attacks for the chosen ratio | RQ4, trade-off figure |

Launch commands: task19 runs its attacks with `run_all.sh` (through `run19.py`) and the other parts directly with Python (`train19.py`, `p1.py`, `p2.py`, `p3.py`, `p3_ablation.py`, `tables19.py`, `figs19.py`, `replay19.py`, `summary19.py`); task20 builds its models with `run_A.sh` (and `run_A_resume.sh`) and runs its attacks with `run_C.sh`, the other steps directly with Python (`store20.py`, `licit20.py`, `clean20.py`, `far20.py`, `c20.py`, `diag20.py`, `e20.py`, `e20_analyse.py`, `tables20.py`, `figs20.py`, `replay20.py`, `summary20.py`); task21 uses `run_A.sh` and `run_C.sh` in the same way, the other steps directly with Python (`train21.py`, `licit21.py`, `far21.py`, `clean21.py`, `c21.py`, `whatif21.py`, `e21.py`, `e21_analyse.py`, `tables21.py`, `fig_tradeoff.py`, `replay21.py`, `summary21.py`). The numbers behind the new tables and the trade-off figure are in `results/task19/`, `results/task20/` and `results/task21/` (summary CSV files, the paper-ready tables as `.csv` and `.tex`, the replay checks, and for task 21 the ratio selection and the deployment what-if).

Task 18 was a review of the manuscript and has no code; tasks 16 and 17 have no code in this repository.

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

`figures/fig_tradeoff.png` is made by `tools/task21/fig_tradeoff.py` from the task 21 results.

## Licence

MIT, see `LICENSE`. This covers the code in this repository only, not SGNN or Elliptic++.

## Citation

Abdulla Amin Aburomman, Deema Al-Heyari, Mamun Bin Ibne Reaz. "Feasibility-Aware Adversarial Training for Evasion-Robust Illicit Account Detection in Bitcoin". Manuscript under review.
