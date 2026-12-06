"""
Summarise the runs written by 02_train_mlp.py and compare them with the paper's numbers.

Usage:  python 03_summarize.py            (reads ./results)
        python 03_summarize.py results_smoke
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "results"

# Paper (Tables 7 and 8, 25 seeds, 75 epochs): (best-epoch test acc %, final-epoch test acc %)
PAPER = {
    "none": (38.77, 38.34), "uniform": (42.54, 41.84), "step_early": (43.13, 42.67),
    "big_step": (43.29, 42.92), "step_late": (40.56, 39.60), "lin_dec": (43.11, 42.69),
    "lin_inc": (41.01, 40.12), "double": (41.46, 41.19), "triple": (33.94, 33.82),
}
ORDER = ["none", "uniform", "step_early", "big_step", "step_late", "lin_dec", "lin_inc",
         "block_2_4", "block_3_5", "double", "triple"]

# ---------------------------- load every JSON file ----------------------------
runs = defaultdict(list)
for path in sorted(glob.glob(os.path.join(FOLDER, "*.json"))):
    with open(path) as f:
        r = json.load(f)
    runs[r["profile"]].append(r)
if not runs:
    sys.exit(f"No result files found in '{FOLDER}'. Run 02_train_mlp.py first.")

loss = {k: np.array([r["test_loss"] for r in v]) for k, v in runs.items()}   # (seeds, epochs)
acc = {k: np.array([r["test_acc"] for r in v]) for k, v in runs.items()}
names = [k for k in ORDER if k in runs]


def sem(a):
    return a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else float("nan")


# ------------------------------ table 1: accuracy ------------------------------
print(f"\nTest accuracy (%), mean +- SEM over seeds        folder: {FOLDER}")
print(f"{'profile':<11} {'seeds':>5} | {'best epoch':>14} {'final epoch':>14} | paper best / final")
for k in names:
    best, fin = acc[k].max(axis=1), acc[k][:, -1]
    p = PAPER.get(k)
    ptxt = f"{p[0]:.2f} / {p[1]:.2f}" if p else "-"
    print(f"{k:<11} {len(fin):>5} | {best.mean():7.2f}+-{sem(best):4.2f} "
          f"{fin.mean():8.2f}+-{sem(fin):4.2f} | {ptxt}")
print("('best epoch' picks the best epoch on the TEST set, like the paper's 'best' column.)")

# --------------------------- table 2: loss and overfitting ---------------------------
print("\nTest loss (cross-entropy)")
print(f"{'profile':<11} | {'final':>7} {'lowest':>7} | rise from lowest to final (mean curve)")
for k in names:
    mean_curve = loss[k].mean(axis=0)
    lo, fin = mean_curve.min(), mean_curve[-1]
    print(f"{k:<11} | {fin:7.3f} {lo:7.3f} | {100 * (fin - lo) / lo:6.1f}%")
print("Paper: uniform dropout's mean test loss rises ~32% from its minimum, big_step only ~4%.")

# ---------------------------- table 3: gain over uniform ----------------------------
if "uniform" in runs:
    print("\nImprovement over uniform dropout (positive = better than uniform)")
    print(f"{'profile':<11} | {'final loss':>11} {'lowest loss':>12} | {'final acc (pp)':>14}")
    u_fin = loss["uniform"][:, -1].mean()
    u_low = loss["uniform"].min(axis=1).mean()
    u_acc = acc["uniform"][:, -1].mean()
    for k in names:
        if k == "uniform":
            continue
        d_fin = 100 * (u_fin - loss[k][:, -1].mean()) / u_fin
        d_low = 100 * (u_low - loss[k].min(axis=1).mean()) / u_low
        d_acc = acc[k][:, -1].mean() - u_acc
        print(f"{k:<11} | {d_fin:+10.2f}% {d_low:+11.2f}% | {d_acc:+14.2f}")
    print("Paper (25 seeds): step_early +17.86% / +1.42% / +0.83 pp;  big_step +22.61% / +2.07% / +1.08 pp")

# ------------------------------ figure: learning curves ------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k in [n for n in ["none", "uniform", "step_early", "big_step"] if n in runs]:
    n_seeds = loss[k].shape[0]
    t = stats.t.ppf(0.975, n_seeds - 1) if n_seeds > 1 else 0.0
    for a, arr, label in [(ax[0], loss[k], "test loss"), (ax[1], acc[k], "test accuracy (%)")]:
        m = arr.mean(axis=0)
        ci = t * arr.std(axis=0, ddof=1) / np.sqrt(n_seeds) if n_seeds > 1 else 0 * m
        x = np.arange(1, len(m) + 1)
        a.plot(x, m, label=k)
        a.fill_between(x, m - ci, m + ci, alpha=0.2)
        a.set_xlabel("epoch"); a.set_ylabel(label)
ax[0].legend()
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/curves.png", dpi=150)
print("\nSaved figures/curves.png")

# ------------------------ figure: sliding a 3-layer block ------------------------
block = [("step_early", "layers 1-3"), ("block_2_4", "layers 2-4"),
         ("block_3_5", "layers 3-5"), ("step_late", "layers 4-6")]
if all(k in runs for k, _ in block):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    labels = [b for _, b in block]
    for a, data, ylab in [(ax[0], loss, "final test loss"), (ax[1], acc, "final test accuracy (%)")]:
        vals = [data[k][:, -1] for k, _ in block]
        a.errorbar(range(4), [v.mean() for v in vals], yerr=[sem(v) for v in vals], fmt="o-", capsize=3)
        a.set_xticks(range(4)); a.set_xticklabels(labels); a.set_ylabel(ylab)
    fig.tight_layout(); fig.savefig("figures/block_slide.png", dpi=150)
    print("Saved figures/block_slide.png   (paper: loss 1.82 -> 3.62, acc 43.1% -> 39.5%)")
