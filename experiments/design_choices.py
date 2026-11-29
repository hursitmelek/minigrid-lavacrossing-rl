"""One-factor-at-a-time ablations: change one setting, keep everything else fixed.

Run one design at a time, the results are saved per design:
    python -m experiments.design_choices --design state_repr
    python -m experiments.design_choices --list

The default value is not re-run by default, because analyze_design.py reuses the
matching rows from the main experiment. Pass --with_default to re-run it anyway.
"""
import argparse
import json
import os
import time

import pandas as pd

from src.config import DESIGN, ENV, EPISODES, EVAL_EPISODES, HP, LAYOUTS, SEEDS
from src.evaluate import evaluate
from src.train import train_tabular

# design name -> (parameter it changes, its default, the alternative values tested)
DESIGNS = {
    "eps_decay":    ("decay",          HP["decay"],            [0.8, 0.99]),
    "lava_penalty": ("lava_penalty",   DESIGN["lava_penalty"], [0.0, 2.0]),
    "alpha":        ("alpha",          HP["alpha"],            [0.05, 1.0]),
    "gamma":        ("gamma",          HP["gamma"],            [0.9]),
    "shaping":      ("shaping",        DESIGN["shaping"],      [0.0]),
    "optimistic_q": ("q_init",         DESIGN["q_init"],       [0.0, 1.0]),
    "actions":      ("n_actions",      ENV["n_actions"],       [7]),
    "state_repr":   ("representation", ENV["representation"],  ["egocentric"]),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=list(DESIGNS))
    ap.add_argument("--list", action="store_true", help="list designs and their values")
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--layouts", type=int, nargs="+", default=LAYOUTS)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--methods", nargs="+", default=["qlearning", "sarsa"])
    ap.add_argument("--eval_episodes", type=int, default=EVAL_EPISODES)
    ap.add_argument("--with_default", action="store_true", help="also re-run the default value")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing result files")
    ap.add_argument("--out", default="results/design")
    args = ap.parse_args()

    if args.list or not args.design:
        for name, (param, default, values) in DESIGNS.items():
            print(f"{name:13s} parameter={param:14s} default={default!s:8s} values={values}")
        raise SystemExit

    param, default, values = DESIGNS[args.design]
    if args.with_default:
        values = [default] + values
    curves_path = f"{args.out}_{args.design}_curves.csv"
    final_path = f"{args.out}_{args.design}_final.csv"
    if os.path.exists(final_path) and not args.overwrite:
        raise SystemExit(f"{final_path} already exists (use --overwrite to replace it).")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    curves, finals = [], []
    for value in values:
        for layout in args.layouts:
            for seed in range(args.seeds):
                for method in args.methods:
                    t0 = time.time()
                    # Everything keeps its default; only `param` is overridden.
                    kwargs = {**HP, **DESIGN, param: value}
                    agent, env, log = train_tabular(method, layout, seed, args.episodes, **kwargs)
                    log.insert(0, "value", str(value))
                    log.insert(0, "design", args.design)
                    log.insert(2, "method", method)
                    log.insert(3, "layout", layout)
                    log.insert(4, "seed", seed)
                    curves.append(log)
                    m = evaluate(agent, env, args.eval_episodes)
                    finals.append(dict(design=args.design, value=str(value), method=method,
                                       layout=layout, seed=seed, **m))
                    print(f"[{args.design}={value}] layout {layout} {method:9s} seed {seed}: "
                          f"success {m['success_rate']:.0f}%  return {m['avg_return']:.3f}  "
                          f"({time.time() - t0:.0f}s)", flush=True)

    pd.concat(curves).to_csv(curves_path, index=False)
    pd.DataFrame(finals).to_csv(final_path, index=False)
    with open(f"{args.out}_{args.design}_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    print("saved", curves_path, ",", final_path, "and config json")
