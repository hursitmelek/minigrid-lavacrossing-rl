"""Summarise the main experiment.

Reads  <prefix>_final.csv  and  <prefix>_curves.csv  written by
experiments/main_fixed.py and produces:
  1. the evaluation table (greedy, after training) -> <prefix>_eval_summary.csv
  2. the training table (convergence, lava rate)   -> <prefix>_train_summary.csv
  3. one learning-curve figure per layout          -> <prefix>_curves_layout<k>.png

Usage: python analyze_main.py [--prefix results/main_fixed]
"""
import argparse
import math
import os
import sys

import pandas as pd

from src.config import WINDOW, XMAX_FACTOR
from src.metrics import per_run_metrics, training_summary
from src.plots import learning_curves, summary_table

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", default="results/main_fixed")
args = ap.parse_args()

final_csv = args.prefix + "_final.csv"
curves_csv = args.prefix + "_curves.csv"
for path in (final_csv, curves_csv):
    if not os.path.exists(path):
        sys.exit(f"File not found: {path}  "
                 f"(run experiments.main_fixed first, from the project root)")

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

print("=== Evaluation after training (greedy, mean/std over agent seeds) ===")
print(summary_table(final_csv, args.prefix + "_eval_summary.csv"))

print("\n=== During training (convergence episode, lava % of training episodes) ===")
print(training_summary(curves_csv, final_csv, args.prefix + "_train_summary.csv", window=WINDOW))

curves = pd.read_csv(curves_csv)
budget = int(curves.episode.max()) + 1
runs = per_run_metrics(curves_csv, final_csv, window=WINDOW)
learners = runs[runs.method.isin(["qlearning", "sarsa"])]
never = int(learners.episodes_to_converge.isna().sum())
print(f"\nSlowest convergence: episode {learners.episodes_to_converge.max():.0f} "
      f"(budget {budget}); runs that never converged: {never} of {len(learners)}")

for layout in sorted(curves.layout.unique()):
    conv = learners[learners.layout == layout].episodes_to_converge
    if conv.isna().any():
        xmax = None
    else:
        # Show a little past the slowest run, rounded up to the next 100 episodes.
        xmax = max(500, int(math.ceil(XMAX_FACTOR * conv.max() / 100) * 100))
    out = f"{args.prefix}_curves_layout{layout}.png"
    learning_curves(curves_csv, layout, out, window=WINDOW, xmax=xmax, clip=(0, 1))
    print(f"saved {out}  (x-axis up to {xmax if xmax else 'full range'})")
