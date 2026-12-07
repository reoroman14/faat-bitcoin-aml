# Rebuilds the four data figures of the paper from the CSV files in results/.
# Usage (from the repository root):  python figures/make_figures.py
# Output: fig_per_step_f1.png, fig_attack_budget.png, fig_eqfpr_robustness.png, fig_operation_usage.png in figures/
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures")

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
})

COL = {"RSE": "#0072B2", "V2-FAAT": "#56B4E9", "RSE-clean": "#E69F00", "SGNN": "#D55E00",
       "GraphSAGE": "#CC79A7", "RF": "#8C8C8C", "XGBoost": "#5A5A5A", "CS-XGBoost": "#2B2B2B"}
MK = {"RSE": "o", "V2-FAAT": "D", "RSE-clean": "v", "SGNN": "s", "GraphSAGE": "P",
      "RF": "^", "XGBoost": "<", "CS-XGBoost": ">"}
NAME_MAP = {"RSE main": "RSE", "V2_r2 alone": "V2-FAAT", "RSE clean": "RSE-clean", "SGNN": "SGNN",
            "GraphSAGE": "GraphSAGE", "RF": "RF", "XGBoost": "XGBoost", "CS-XGB": "CS-XGBoost"}


def panel_letter(ax, letter):
    # bold panel letter outside the top-left corner of the axes
    ax.text(-0.25, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def fig_per_step():
    # Illicit-class F1 per test time step (35-49) under protocol P2 with causal address features.
    # SGNN is a single run (seed 1); the tree models are the mean of 5 seeds.
    st = pd.read_csv(os.path.join(RES, "per_step_task04.csv"))
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.axvspan(42.5, 49.5, color="0.93", zorder=0)
    ax.text(46, 1.02, "after the dark-market shutdown", ha="center", va="bottom", fontsize=8,
            color="0.35", transform=ax.get_xaxis_transform())
    series = [("SGNN", "SGNN_F1_causal"), ("RF", "RF_F1_causal_mean"),
              ("XGBoost", "XGB_F1_causal_mean"), ("CS-XGBoost", "CS-XGB_F1_causal_mean")]
    for name, c in series:
        ax.plot(st.time_step, st[c], marker=MK[name], ms=4, lw=1.6 if name == "SGNN" else 1.0,
                color=COL[name], label=name, zorder=3 if name == "SGNN" else 2)
    ax.set_xlabel("Test time step")
    ax.set_ylabel("Illicit-class F1")
    ax.set_xticks(range(35, 50, 2))
    ax.set_xlim(34.5, 49.5)
    ax.set_ylim(-0.03, 1.0)
    ax.legend(loc="lower left", ncol=2)
    fig.savefig(os.path.join(OUT, "fig_per_step_f1.png"))
    plt.close(fig)


def fig_attack_budget():
    # Greedy query attack (S1) with label-blind donors (D1) on correctly flagged illicit P2 test addresses.
    # Values from results/task_06_summary.csv (tree models) and the task 7 SGNN run on the corrected graph.
    K = [2, 5, 10]
    succ = {"SGNN": [0.93, 37.16, 70.78], "RF": [6.48, 44.95, 71.45],
            "XGBoost": [2.28, 37.74, 85.84], "CS-XGBoost": [6.35, 72.05, 91.40]}
    fee = {"SGNN": [0.000333, 0.001312, 0.002672], "RF": [0.000427, 0.001253, 0.002004],
           "XGBoost": [0.000380, 0.001332, 0.002421], "CS-XGBoost": [0.000371, 0.001430, 0.001843]}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 2.9), gridspec_kw={"wspace": 0.45})
    for m in succ:
        lw = 1.6 if m == "SGNN" else 1.0
        a1.plot(K, succ[m], marker=MK[m], ms=4.5, color=COL[m], lw=lw, label=m)
        a2.plot(K, np.array(fee[m]) * 1000, marker=MK[m], ms=4.5, color=COL[m], lw=lw)
    a1.set_xticks(K)
    a1.set_xlabel("Budget K (new transactions)")
    a1.set_ylabel("Flagged addresses evaded (%)")
    a1.set_ylim(-3, 100)
    a2.set_xticks(K)
    a2.set_xlabel("Budget K (new transactions)")
    a2.set_ylabel("Mean extra fee (mBTC)")
    a2.set_ylim(0, 3)
    for ax in (a1, a2):
        ax.margins(x=0.06)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4)
    panel_letter(a1, "a")
    panel_letter(a2, "b")
    fig.savefig(os.path.join(OUT, "fig_attack_budget.png"))
    plt.close(fig)


def fig_eqfpr():
    # Clean recall vs recall after the strongest attack (K = 10) at validation FPR 0.5%, 1% and 2%.
    eq = pd.read_csv(os.path.join(RES, "eqfpr_table_K10.csv"))
    e = eq[eq.level != "own"].copy()
    e["m"] = e.model.map(NAME_MAP)
    e["o"] = e.level.map({"fpr0.005": 0, "fpr0.01": 1, "fpr0.02": 2})
    order = ["RSE", "V2-FAAT", "GraphSAGE", "RSE-clean", "SGNN", "RF", "XGBoost", "CS-XGBoost"]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot([0.38, 0.7], [0.38, 0.7], ls="--", lw=0.8, color="0.6", zorder=0)
    for m in order:
        d = e[e.m == m].sort_values("o")
        main = m in ("RSE", "V2-FAAT")
        ax.plot(d.clean_recall, d.recall_after_best, marker=MK[m], ms=5, color=COL[m],
                lw=1.6 if main else 1.0, label=m, zorder=3 if main else 2)
    ax.set_xlabel("Clean test recall")
    ax.set_ylabel("Recall after strongest attack")
    ax.set_xlim(0.38, 0.70)
    ax.set_ylim(-0.03, 0.70)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.text(0.385, 0.66, "points per model: validation FPR 0.5%, 1%, 2%", fontsize=8, color="0.35", va="top")
    fig.savefig(os.path.join(OUT, "fig_eqfpr_robustness.png"))
    plt.close(fig)


def fig_operation_usage():
    # Share of successful beam-search (S2) attacks at K = 10 that used each operation at least once.
    ops = pd.read_csv(os.path.join(RES, "op_usage.csv"))
    o = ops[(ops.strategy == "S2") & (ops.K == 10)].copy()
    o["m"] = o.model.map(NAME_MAP)
    rows = ["SGNN", "RF", "XGBoost", "CS-XGBoost", "RSE-clean", "V2-FAAT", "RSE"]
    o = o.set_index("m").loc[rows]
    opnames = ["A1", "A2", "A3", "A4", "A5", "A6"]
    oplab = ["A1 fresh\naddress", "A2 output\nsplit", "A3 hop", "A4 decoy\nself-tx", "A5 fee", "A6 timing"]
    M = o[opnames].values
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.6 else "black")
    ax.set_xticks(range(6))
    ax.set_xticklabels(oplab)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r} (n={int(o.loc[r, 'n_success'])})" for r in rows])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Share of successful attacks")
    cb.set_ticks([0, 0.5, 1])
    fig.savefig(os.path.join(OUT, "fig_operation_usage.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_per_step()
    fig_attack_budget()
    fig_eqfpr()
    fig_operation_usage()
    print("figures written to", OUT)
