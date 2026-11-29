"""Summarise one ablation and compare it against the main experiment's default.

Reads  <design_prefix>_<design>_final.csv  and  _curves.csv  from
experiments/design_choices.py, and takes the DEFAULT row from the main
experiment (<main_prefix>_*.csv) so the default value does not have to be
re-run. This only works if both used the same seeds and the same budget.

Produces, for the chosen design:
  1. the evaluation table (greedy, after training) -> _<design>_eval_summary.csv
  2. the training table (convergence, lava rate)   -> _<design>_train_summary.csv
  3. one figure per layout, one panel per method, one line per value,
     the default drawn in black                    -> _<design>_layout<k>.png

Usage: python analyze_design.py --design eps_decay
"""
import argparse
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from experiments.design_choices import DESIGNS
from src.config import FRAC, LAST, WINDOW, XMAX_FACTOR
from src.metrics import convergence_episode, optimal_returns

ap = argparse.ArgumentParser()
ap.add_argument("--design", default="eps_decay", choices=list(DESIGNS))
ap.add_argument("--main_prefix", default="results/main_fixed")
ap.add_argument("--design_prefix", default="results/design")
args = ap.parse_args()

design = args.design
paths = dict(main_curves=args.main_prefix + "_curves.csv",
             main_final=args.main_prefix + "_final.csv",
             d_curves=f"{args.design_prefix}_{design}_curves.csv",
             d_final=f"{args.design_prefix}_{design}_final.csv")
for path in paths.values():
    if not os.path.exists(path):
        sys.exit(f"File not found: {path}  "
                 f"(run the main experiment / this design first, from the project root)")

param, default, values = DESIGNS[design]
default_label = f"{default} (default)"


def shown(value):
    """Label a value, marking the default one so it stands out in the legend."""
    value = str(value)
    return default_label if value == str(default) else value


labels = [default_label] + [str(v) for v in values if str(v) != str(default)]

d_curves = pd.read_csv(paths["d_curves"], dtype={"value": str})
d_final = pd.read_csv(paths["d_final"], dtype={"value": str})
d_curves["value"] = d_curves["value"].map(shown)
d_final["value"] = d_final["value"].map(shown)
methods = sorted(d_final.method.unique())
layouts = sorted(d_final.layout.unique())
seeds = sorted(d_final.seed.unique())

opt = optimal_returns(paths["main_final"])

# The ablation runs usually skip the default value, so borrow those rows from
# the main experiment, keeping only the matching methods, layouts and seeds.
if default_label not in set(d_final.value):
    def matching_rows(df):
        return df[df.method.isin(methods)
                  & df.layout.isin(layouts)
                  & df.seed.isin(seeds)].copy()

    main_curves = matching_rows(pd.read_csv(paths["main_curves"]))
    main_final = matching_rows(pd.read_csv(paths["main_final"]))
    if main_curves.empty:
        sys.exit("The main experiment has no rows for these methods/layouts/seeds.")
    main_curves.insert(0, "value", default_label)
    main_final.insert(0, "value", default_label)
    d_curves = pd.concat([main_curves, d_curves])
    d_final = pd.concat([main_final, d_final])

budgets = d_curves.groupby("value").episode.max().add(1)
if budgets.nunique() > 1:
    print("WARNING: training budgets differ between values:\n", budgets.to_string(), "\n")
budget = int(budgets.max())

rows = []
for (value, method, layout, seed), g in d_curves.groupby(["value", "method", "layout", "seed"]):
    g = g.sort_values("episode")
    rows.append(dict(
        value=value, method=method, layout=layout, seed=seed,
        episodes_to_converge=convergence_episode(g["return"].to_numpy(),
                                                 FRAC * opt[layout], WINDOW),
        train_lava_pct=100 * (g.outcome == "lava").mean(),
        train_lava_pct_last=100 * (g.outcome.tail(LAST) == "lava").mean()))
runs = pd.DataFrame(rows)

# Order the values so the default always comes first in tables and legends.
for df in (d_final, runs):
    df["value"] = pd.Categorical(df["value"], categories=labels, ordered=True)
keys = ["layout", "method", "value"]


def count_converged(column):
    return int(column.notna().sum())


eval_cols = ["avg_return", "success_rate", "lava_rate", "avg_steps"]
eval_tab = d_final.groupby(keys, observed=True)[eval_cols].agg(["mean", "std"]).round(3)
train_tab = runs.groupby(keys, observed=True).agg(
    converge_mean=("episodes_to_converge", "mean"),
    converge_std=("episodes_to_converge", "std"),
    n_converged=("episodes_to_converge", count_converged),
    n_seeds=("seed", "count"),
    lava_mean=("train_lava_pct", "mean"), lava_std=("train_lava_pct", "std"),
    lava_last_mean=("train_lava_pct_last", "mean"),
    lava_last_std=("train_lava_pct_last", "std")).round(2)
eval_tab.to_csv(f"{args.design_prefix}_{design}_eval_summary.csv")
train_tab.to_csv(f"{args.design_prefix}_{design}_train_summary.csv")

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
print(f"=== {design} (parameter '{param}', default {default}) | "
      f"{len(seeds)} seeds, budget {budget} episodes ===")
print("\n--- Evaluation after training (greedy, mean/std over agent seeds) ---")
print(eval_tab)
print("\n--- During training (convergence episode; n_converged = seeds that converged) ---")
print(train_tab)

palette = plt.get_cmap("tab10")
for layout in layouts:
    conv = runs[runs.layout == layout].episodes_to_converge
    if conv.isna().any():
        xmax = None
    else:
        xmax = max(500, int(math.ceil(XMAX_FACTOR * conv.max() / 100) * 100))

    fig, axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4),
                             sharey=True, squeeze=False)
    for ax, method in zip(axes[0], methods):
        for i, value in enumerate(labels):
            g = d_curves[(d_curves.layout == layout)
                         & (d_curves.method == method)
                         & (d_curves.value == value)]
            if g.empty:
                continue
            wide = g.pivot(index="episode", columns="seed", values="return")
            m = wide.rolling(WINDOW, min_periods=1).mean().mean(axis=1)
            is_default = value == default_label
            ax.plot(m.index, m, label=value,
                    color="black" if is_default else palette(i),
                    lw=2.2 if is_default else 1.3)
        if xmax is not None and xmax < budget:
            ax.set_xlim(0, xmax)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"{method}", fontsize=10)
        ax.set_xlabel("Training episode")

    axes[0][0].set_ylabel(f"Average return (moving avg, window={WINDOW})")
    axes[0][-1].legend(title=param, fontsize=8)
    if xmax is not None and xmax < budget:
        shown_range = f"first {xmax} of {budget} episodes"
    else:
        shown_range = f"{budget} episodes"
    fig.suptitle(f"{design}, layout seed {layout} "
                 f"({shown_range}; mean over {len(seeds)} seeds)", fontsize=10)
    fig.tight_layout()
    out = f"{args.design_prefix}_{design}_layout{layout}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out, f"(x-axis up to {xmax if xmax else 'full range'})")
